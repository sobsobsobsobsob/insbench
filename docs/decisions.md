# Decision log

Format: date · decision · alternatives considered · rationale. Newest entries at
the bottom. Entries marked **owner-approved** change the project overview and
were agreed with the product owner; the others are agent decisions within the
overview's "decide independently" rules.

---

## D-001 · 2026-10-08 · Working name `insbench`

Answered by D-239 (2026-12-22, owner): the name `insbench` is final.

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

Amended by D-185 (2026-12-17, owner-approved): the repository stays private
until `1.0.0rc1` and becomes public at rc1 (runbook step 8). Until then
`ci.yml` runs the reduced private matrix of D-185: the full suite on macOS
and Windows (`test-os`) runs on pushes to `main`, by hand and weekly, not
on pull requests (spec §14.13.2).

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

Confirmed by D-176 (2026-12-17): the requirement stays `numpy>=2.1,<3`.
Outside `VERIFIED_NUMPY` (spec §14.11.4) `make_task` warns once per process
with `ReproducibilityWarning`, and the data clause of major 1 holds only
for a verified numpy.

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

Amended by D-160 (2026-12-17, owner-approved): hard invariant 2 gains one
sentence. For a `KeyedSeed` (the hidden tasks of a suite only) a sample
stream takes its entropy from E(s, k) = u128(HMAC-SHA-256(s as 16 bytes
big-endian, b"insbench.keyed-stream.v1" followed by each element of the
spawn key as 4 bytes big-endian)) instead of the seed; the domain, the
spawn key and `PCG64DXSM` are unchanged, and `world_stream` refuses a
`KeyedSeed`. For a plain `int` seed nothing changes (spec §14.5).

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

Amended by D-161 (2026-12-17): the canonical byte form of an exact column
(`canonical_bytes`) is defined once, in `insbench/_digest.py`, and shared
by the golden files, the frozen manifest (D-177) and the suite manifests;
the golden files are unchanged.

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

Amended by D-217 (2026-12-22): the family with a varying `X` structure was not
adopted; what this entry says about the family of insbench holds.

Confirmed by D-161, D-162 and D-172 (2026-12-17): the test part of a
hidden v1.0 task publishes its features, recorded exposure and start date,
and none of them depends on `dgp_seed` (the test ids, `X` and exposure are
equal across tuning worlds 7 and 8 at levels 2 and 4). The truth gate
therefore compares world-dependent training digests (D-162). Widening keeps
this entry: under `world_structure="wide"` `X` equals that of the narrow
task with the same seeds, bit for bit; only the risk functions widen
(D-172).

- **Decision:** the feature DAG and its parameters are fixed (spec §4) and
  depend only on knobs; `dgp_seed` changes the risk functions only.
- **Alternatives:** sample the DAG parameters per world.
- **Rationale:** feature distributions are calibration targets; cards stay
  small; published test features of hidden v1.0 worlds reveal nothing about
  `dgp_seed`.

## D-021 · 2026-10-08 · Exposure in whole days, independent of features (v0.1)

Amended by D-087: renewals and cancellations are deferred, so in v0.3
exposure stays this draw, independent of the features and of the start date
(D-102).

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

Amended by D-217 (2026-12-22): 4000–4019 were never built and stay reserved;
10000–10999 are worlds of the one family of insbench (W3), with their own
registration entry.

Extended by D-058: each acceptance world draws its portfolio with `seed` =
`dgp_seed`. Extended by D-090: the criteria of v0.3 are checked on fresh
worlds `dgp_seed` 2000–2019; 1000–1019 keep those of v0.1 and v0.2.

Extended by D-157, D-174 and D-179 (2026-12-17): one table of reserved
`dgp_seed` ranges (spec §14.1) adds 100–199 (the margin test of the wide
candidate rule only), 4000–4019 and 10000–10999 (the wide family,
registered by the entry of D-174 step 5), 5000–5019 (the D-071 criterion,
registered by D-179) and the seed blocks of the suites from 27 100 000. No
world of a new range is generated before its registration entry.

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

Amended by D-089: when `X` has `vehicle_model` or `postcode`, `PoissonGLM`
adds one-hot blocks of them to this design (the flat GLM, D-099).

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

Status: approved with the owner's revision of 2026-12-12 (the overview's
`nonlin` item reads "Every summand is standardised and saturated
(D-027)"); frozen by the owner's freeze decision of 2026-12-17 (D-177).

Superseded in part by D-052: a smooth shape of `nonlin` is saturated on its
standardised B-spline coefficients, not on its values. The measurements, the
residual effect and the rationale's "exact variance shares" below describe
the construction before D-051; current tails are in D-061, the corners of
the box in D-051. The design of the revision that the owner approved on
2026-12-12 keeps the saturation.

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): the
saturation sat(v) = 3·tanh(v/3) and its limit 3
(`insbench.components._numerics.SATURATION`) are part of the data frozen
for major 1.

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

Status: superseded by D-053 (reverted); no approval is pending.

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

Amended by D-069 and D-076: `Report` gains the fields `target` and `power`.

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

Amended by D-102: a dataset with start dates must also have the task's
start dates at those ids.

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

Amended by D-175 (2026-12-17, owner-approved): from 1.0 the top-level
namespace has 15 entries, the 8 names of 0.4 (`Card`, `Ceilings`,
`Dataset`, `Report`, `Task`, `list_levels`, `make_task`, `postcode_table`)
plus `evaluate`, `evaluate_severity`, `evaluate_pure_premium`,
`Calibration`, `WorldError`, `ReproducibilityWarning` and `__version__`.
Every module other than `insbench` and `insbench.baselines` is internal,
and `insbench.suite` is provisional (spec §14.10).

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

Amended by D-099: on the sparse engine (`X` with hc columns) the rule runs in
one pass, the warning names the first 10 columns, and a dependent column gets
coefficient 0 with NaN covariance in its own row and column only.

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

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): the
driver-age anchor, its shape weight Uniform(2, 3) and the presets of this
entry are frozen for major 1. The exaggerated level-1 U stays a modelling
choice without a source: "frozen, no source" in `docs/calibration.md` and
a line in `docs/limitations.md`.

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

Amended by D-095: a sixth coupling, `postcode` ← the latent density position,
with the streams `features/couple_postcode` and `features/ghost_density`.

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

Amended by D-084: R also holds `vehicle_model` and `postcode` when the truth
uses them (weight > 0), so it then depends on `n_vehicle_models` and
`n_postcodes`; it still never depends on portfolio knobs.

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

Replaces the expected-winner criterion (D-028, D-030, D-048). Amended by
D-097: both classes stay on the ten base features; at level 3, 1 − additive
also holds the vehicle-model and postcode effects. The acceptance worlds had
been run once before, under the expected-winner criterion (D-250).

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

Extended by D-090: the v0.3 criteria use the fresh worlds 2000–2019, also
with `seed` = `dgp_seed`; the benchmark scripts refuse the sample seed of an
acceptance world on any other world.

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

Amended by D-217 (2026-12-22): card schema 5 never left the development branch;
the schema of 1.0 is version 4 (D-226).

Amended by D-063: the `inter` section lost `on_nonlin` and `nonlin_share`
before version 1 was released, so the version stays 1. Amended by D-078:
schema version 2 since v0.2 (new knobs, `world["severity"]`); cards of
version 1 are refused with a message on how to regenerate them. Amended by
D-092: schema version 3 since v0.3; cards of versions 1 and 2 are refused.

Amended by D-178 (2026-12-17): schema version 4 since v0.4 (D-133, D-142)
and 5 since v1.0, which adds the knob `world_structure` (D-171). Older
schemas are no longer only refused: `Card.from_dict` and `Card.from_json`
read every schema from `MIN_READABLE_SCHEMA` (4) on and upgrade it
(`_upgrade_4_to_5` inserts `"world_structure": "narrow"`); the constructor
accepts the current schema only; schemas 1–3 stay refused with the message
on how to regenerate. Every 1.y reads every card written by a 1.x with
x ≤ y (D-176). `Card` refuses a seed whose type is not exactly `int`.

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

## D-063 · 2026-12-12 · `inter` is residualised only on additive functions of its own features — owner-approved

Revises D-016 for `inter`; supersedes the `inter` parts of D-043, D-051 and
D-054. Status: changes the overview's statement on `inter`, which rests on
an owner-approved entry (D-016); approved by the owner on 2026-12-12, at the
start of stage v0.2.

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
    is enforced on load. `schema_version` stayed 1 (D-060; 2 since v0.2,
    D-078).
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

## D-064 · 2026-12-12 · Severity knobs of v0.2; `target_sev` 2 000 — owner-approved

Confirmed by the owner's freeze decision of 2026-12-17 (D-177):
`target_sev` 2 000 and `sev_signal_strength` 0.3 are frozen for major 1
without a source: "frozen, no source" in `docs/calibration.md`, a line in
`docs/limitations.md`.

- **Decision:** six knobs are appended to `KNOB_NAMES` after
  `full_year_share`, with the same defaults at levels 0, 1 and 2:
  `target_sev` 2000.0 in [1e-6, 1e9], `sev_signal_strength` 0.3 in (0, 3],
  `severity_family` `"gamma"` or `"lognormal"`, `tail_prob` 0.0 in [0, 0.5],
  `tail_alpha` 2.5 in (1, 20], `freq_sev_dependence` 0.0 in [−1, 1] with
  ρ > −1/(2φ) when `frailty_var` φ > 0 (spec §10.1). The four knobs of the
  overview leave `FUTURE_KNOBS`; `target_sev` and `sev_signal_strength` are
  new. The owner chose the default 2 000 on 2026-12-12 as a provisional
  value without a source (calibration.md).
- **Alternatives:** a target severity of 1 (a unit-free severity, which hides
  the scale from a user who compares with real data); a source-backed default
  (none was available, and a number without a source needs the owner's
  approval); a severity spread tied to `signal_strength` (one knob for two
  different things).
- **Rationale:** the severity needs a level and a spread, like the frequency
  (`target_freq`, `signal_strength`); 0.3 makes the severity signal weaker
  than the frequency signal, as in motor portfolios, and is provisional. The
  cross-constraint keeps Var Θ^ρ finite (E[Θ^{2ρ}] exists iff 1/φ + 2ρ > 0),
  so the mean severity of a portfolio converges at the usual rate. The ranges
  are wide on purpose; validation rejects only values that break the
  mathematics.

## D-065 · 2026-12-12 · The true severity is built like the frequency, with density reversed — owner-approved

- **Decision:** log μ⁰ = γ₀ + s_sev η̃_sev, with η_sev built by the code of
  the frequency components (same level weights, step share and interaction
  settings) from independent world streams `sev_lin`, `sev_nonlin`,
  `sev_inter`. The directions are those of the frequency except `density`,
  which lowers severity (linear sign −1, smooth shape `"decreasing"`, anchor
  +e^{−t/3}). γ₀ is closed-form so that the claim-weighted (eλ) mean of
  `mu_true` on R equals `target_sev`. Chosen by the owner on 2026-12-12 as a
  provisional prior (spec §10.3).
- **Alternatives:** a log-linear severity only (no level structure for
  severity models to find); a severity that reuses the frequency's η with a
  correlation knob (no independent structure; the frequency directions would
  carry over unchanged); a dedicated severity design with its own features.
- **Rationale:** one construction for both truths keeps the levels comparable
  (linear at level 0, shapes at level 1, interactions at level 2) and the
  code shared; independent streams make the two truths differ while each
  stays reproducible. Dense urban areas have more but smaller claims, so
  density is the one direction that flips; the others are kept for lack of a
  source and are provisional.

## D-066 · 2026-12-12 · Claim-size bodies of mean 1 and coefficient of variation 1

- **Decision:** the gamma body has shape κ = 1 (`GAMMA_SHAPE`), the lognormal
  body σ = √log 2 (`LOGNORMAL_SIGMA`). Both have mean 1 and coefficient of
  variation 1, so `severity_family` changes the shape of the body, not its
  first two moments. κ and σ are constants, not knobs (provisional;
  calibration.md).
- **Alternatives:** κ and σ as knobs (more surface before any source says
  which values matter); bodies with different CVs (then the family would
  change the noise level as well as the shape).
- **Rationale:** with equal moments the family is a pure shape choice: a model
  that is right in mean is scored alike under both bodies, and the ±5 %
  acceptance argument (D-071) holds for both. Turning κ and σ into knobs
  later appends knobs and is compatible.

## D-067 · 2026-12-12 · Spliced Pareto tail, one 52-bit key per claim, normalised over the key grid

- **Decision:** claim j of policy i has the size Y(u) with u = (K + ½)·2⁻⁵²
  for one key K = `integers(0, 2**52)` from the sample stream `amounts`
  (one vectorised draw for all claims, in policy order). With p = `tail_prob`
  > 0, Y′ is the body quantile below u = 1 − p and the Pareto quantile
  x_m((1 − u)/p)^{−1/α} above, with x_m the body's (1 − p) quantile, so Y′
  is continuous. Y = Y′/m, where m is the mean of Y′ over the 2⁵² equally
  likely keys, in closed form: the body's partial expectation with a
  first-order boundary term plus the exact tail sum, evaluated by a head sum
  and the midpoint Euler–Maclaurin formula (spec §10.4). The tail is chosen
  by the exact comparison 1 − u ≤ p, and x_m comes from the complementary
  inverse functions of p. Implementation: n_t, the number of tail keys, is
  computed exactly (`fractions.Fraction`); the head of S_s has 64 terms and
  the Euler–Maclaurin series four correction terms (truncation below 10⁻¹⁸
  relative); the integral term uses expm1 when (1 − s) log(n/a) ≤ 1 and a
  difference of powers otherwise; when no key lies in the tail (p < 2⁻⁵³) m
  is PE(x_m) + p·x_m, continuous in p; m is cached per (family, p, α).
- **Review finding (2026-12-12):** the first implementation normalised by the
  mean of the continuous distribution. The keys never reach 1 − u < 2⁻⁵³, so
  for α near 1 the expected amount was below `mu_true`: by 67 % at α = 1.01,
  2.8 % at α = 1.1 and 3·10⁻⁶ at α = 1.5 (gamma, p = 0.05), below 6·10⁻⁹ for
  α ≥ 2. That broke hard invariant 4 (`mu_true` is the expected severity).
- **Alternatives:** raising the lower bound of `tail_alpha` to 1.5 or 2 (the
  overview sets α > 1, and a smaller bias would remain); documenting the
  bias (breaks invariant 4); a mixture draw (one uniform chooses body or
  tail, a second the size: two draws per claim and a discontinuous Y′);
  more key bits (the shortfall does not vanish as α → 1).
- **Rationale:** one key per claim keeps the claims prefix-stable and the
  inverse CDF monotone, so the largest claims of a portfolio come from the
  largest keys. With the grid normaliser, E[amount | x] = `mu_true` holds for
  every α > 1 up to about 10⁻¹⁴, and for α ≥ 2 m differs from the continuous
  mean by less than 10⁻⁸. For α < 2 the sampled tail is a Pareto truncated
  at the 1 − 2⁻⁵³ quantile; its mean is exact but sample means converge very
  slowly, which is a property of such tails.

## D-068 · 2026-12-12 · Frequency–severity dependence through the shared frailty

- **Decision:** with φ > 0 and ρ = `freq_sev_dependence` ≠ 0 the amounts of
  policy i are multiplied by g_i = Θ_i^ρ / E[Θ^ρ], where Θ_i is the frailty
  of the counts (the same `frailty` draw) and E[Θ^ρ] =
  φ^ρ Γ(1/φ + ρ)/Γ(1/φ), accurate to a relative 10⁻¹³ (Stirling series for
  large 1/φ). `mu_true` = μ⁰(1 + ρφ), since the claim-weighted mean of g is
  E[Θ^{1+ρ}]/E[Θ^ρ] = 1 + ρφ.
- **Alternatives:** a copula between counts and amounts (no closed-form
  truth); dependence through the features only (no unobserved dependence to
  model); g without the normaliser E[Θ^ρ] (then the knob would also move the
  level).
- **Rationale:** Θ is already the unobserved heterogeneity of the counts, so
  ρ > 0 makes policies with more claims than their features suggest have
  larger claims too, and ρ < 0 the opposite. The truth stays closed-form,
  and a severity model sees the dependence only through the claims it is
  given, as with real data. The frequency data do not change, since Θ is
  reused, not redrawn.

## D-069 · 2026-12-12 · Separate evaluation methods with Tweedie deviances and Bregman weights — owner-approved

- **Decision:** `Task.evaluate_severity(pred, on=)` (truth `mu_true`, weight
  eλ, Tweedie power 2) and `Task.evaluate_pure_premium(pred, on=,
  power=1.5)` (truth `pp_true`, weight e, power p ∈ (1, 2)); `Task.evaluate`
  is unchanged. `Report` gains `target` and `power` at the end, validated as
  a pair (frequency 1, severity 2, pure premium p). Excess, c* and Score are
  defined as for the frequency with the Tweedie deviance of the target. The
  owner chose separate methods on 2026-12-12 (spec §10.7).
- **Alternatives:** one `evaluate(pred, on=, target=)` (a keyword that
  changes the meaning of the first argument); weights e for severity (scores
  a severity model on policies by exposure rather than by expected claims,
  so the expected excess observed deviance would no longer equal Excess).
- **Rationale:** with these weights the unit-deviance difference is affine in
  the response, so Excess equals the expected excess observed deviance per
  unit weight for every family, tail and ρ, without claim noise (§8.1).
  Separate methods keep the v0.1 API and its frozen report untouched.

## D-070 · 2026-12-12 · Command line `insbench generate`

- **Decision:** a console script `insbench` (and `python -m insbench`) with
  `generate --out DIR` writing `policies`, `claims`, `truth` (CSV by
  default, Parquet with the extra `insbench[parquet]`) and `card.json`;
  `--set KEY=VALUE` for knob overrides, parsed as JSON when possible;
  `levels` and `--version`. Exit status 2 for argument and knob errors, 1
  for I/O conflicts; nothing is overwritten without `--overwrite` (spec
  §10.9). The CLI uses only the standard library (`argparse`).
- **Alternatives:** `click` or `typer` (a new core dependency, which needs the
  owner's approval); Parquet as the default (needs pyarrow, a heavy
  dependency, for every user).
- **Rationale:** the overview asks for `insbench generate`; argparse is
  enough for two subcommands with a handful of options and keeps the core
  dependencies as they are. CSV written by pandas holds the shortest repr of
  every float, which reads back exactly with a correctly rounding reader
  (D-081), so files are as reproducible as the objects.

## D-071 · 2026-12-12 · Acceptance protocol of v0.2

Answered by D-179 (2026-12-17, owner-approved): criterion (2) runs on
1 000 000 policies in the worlds 1000–1019 and, in addition, in twenty
fresh pre-registered level-0 worlds 5000–5019 (`seed` = `dgp_seed`), with
the threshold p ≥ 0.001 unchanged. As this entry requires, D-179 says that
the decision was taken after the failure of world 1015 at 200 000
policies; it is argued from the tuning worlds alone (the measured size
below), and the result of world 1015 at the new size is accepted whatever
it is. The size, the threshold and both world lists do not change again.

- **Decision:** (1) mean severity Σ amount / Σ N within ±5 % of `target_sev`
  on 1 000 000 policies (`dgp_seed` = `seed` = 1000) at levels 0, 1, 2 in
  three settings (defaults; lognormal, p 0.05, α 2.5, ρ 0.5; gamma, p 0.05,
  α 2.2, ρ −0.5); (2) `coefficient_recovery(task, target="severity")` with
  robust joint Wald p ≥ 0.001 in the 20 acceptance worlds at level 0
  (200 000 policies, training part); (3) the v0.1 world snapshots
  byte-identical and every severity knob leaves the policies, λ and the
  split unchanged (spec §10.10).
- **Threshold argument (as D-047):** about 56 000 claims; the CV of one
  amount is at most about 2.3 (body and tail at most 2.07 at α = 2.2, plus
  the spread of `mu_true` and of g), so the relative sd of the mean is about
  1 % and ±5 % is a band of about 5 sd: a correct generator fails with
  probability below 10⁻⁶ per setting, and a level error of 10 % fails
  almost surely.
  The Wald criterion is that of v0.1 (D-047), with clustered errors since
  the claims of a policy share Θ.
- **Measured size (2026-12-13, tuning worlds only):** the argument "a
  correct world fails with probability 0.001" does not hold for the
  severity at this size. 200 000 policies give only about 9 000 training
  claims, and with exponential amounts (kurtosis 9) the noise of the
  39 × 39 sandwich makes W stochastically larger than χ²₃₉ (like Hotelling's
  T² with about 800 effective degrees of freedom). On `dgp_seed` 0–199:
  p < 0.001 in 2 worlds, mean W 41.4; in 30 000 redraws of the amounts the
  size at the 0.001 level is 0.33 % (0.26–0.41 %), so at least one of 20
  correct worlds fails with probability about 6.5 %, not 2 %. The single
  standard errors are fine; HC2 and HC3 reduce the excess only slightly; a
  model-based covariance with Pearson dispersion has size 0.13 %; on
  1 000 000 policies (about 45 000 claims) the clustered test has nominal
  size (0 of 200 worlds below 0.001, KS p 0.96; 0.10 % in 3 000 redraws).
- **Result in the acceptance worlds:** 19 of 20 pass; `dgp_seed` 1015 has
  p = 1.06e-4. The criterion was not changed and the test not relaxed. The
  owner decides; the recommended change, argued from the tuning worlds alone,
  is to run this criterion on 1 000 000 policies (about +20 s per acceptance
  run). If it is adopted after this failure, the decision must say so, and
  the result of world 1015 at the new size is accepted whatever it is (its
  1 000 000-policy portfolio contains its 200 000 policies, so it is not an
  independent draw).
- **Alternatives:** criteria on α ≤ 2 (infinite variance: no sd-based band
  exists); a tighter band (fewer sd of margin for nine settings).
- **Rationale:** the overview's acceptance ("the mean severity is within
  ±5 % of the target at tail_alpha > 2; the gamma GLM at level 0 recovers
  the severity coefficients; with severity switched off, the frequency data
  equal those of v0.1") made testable. There is no switch for severity:
  the frequency data are identical for every value of the severity knobs,
  which is stronger.

## D-072 · 2026-12-12 · Baselines `GammaGLM` and `LightGBMTweedie`

Amended by D-080: `LightGBMTweedie` is trained in the unit c = ΣS Σe /
(ΣN)², label S/(e c), `init_score` 2 log(ΣN/Σe). Amended by D-089:
`GammaGLM` keeps its v0.2 design and ignores `vehicle_model` and
`postcode`, so it no longer has the design of `PoissonGLM` when `X` has them.

- **Decision:** `GammaGLM` fits log E[amount] on the design of `PoissonGLM`
  by IRLS with one row per claiming policy (response S/N, weight N), which
  gives the per-claim estimates, and a robust covariance clustered by policy.
  `LightGBMTweedie` fits S/e with weight e, power 1.5 and the
  hyperparameters of `LightGBMPoisson`. `Null` and `Oracle` take a keyword
  `target`; `coefficient_recovery` takes `target="severity"` (spec §10.8).
- **Alternatives:** one row per claim (the same estimates, M rows instead of
  the number of claiming policies); a frequency × severity product as the
  only pure-premium baseline (it is documented as a combination instead);
  tuning LightGBM per target (scores are results, not criteria, and fixed
  hyperparameters keep runs comparable).
- **Rationale:** the overview names a gamma GLM and a Tweedie LightGBM; the
  clustered covariance is what makes the Wald test of recovery valid when
  amounts of one policy share Θ.

## D-073 · 2026-12-12 · Validation of the severity knobs

- **Decision:** `insbench.config.SEVERITY_FAMILIES` = ("gamma", "lognormal")
  is a public constant, the one list that `claims` and the CLI use. An
  unknown family name raises `ValueError` naming the closest family by
  `difflib.SequenceMatcher` ratio on the lower-cased input, always given
  (no cutoff; ties go to the first family). The cross-constraint is checked
  literally as ρ > −1.0/(2.0 φ), after the range checks, so a value on the
  bound is refused and an out-of-range ρ is reported as a range error first.
  In `list_levels` the `severity_family` column has object dtype, with
  `None` at the unavailable levels.
- **Alternatives:** the names hard-coded in each validator;
  `difflib.get_close_matches` with its 0.6 cutoff (sometimes no suggestion);
  the equivalent form 1 + 2ρφ > 0 (rounds differently near the bound);
  pandas' inferred string dtype (differs between pandas 2.2 and 3).
- **Rationale:** one source for the family names; a suggestion for the likely
  typos ("Gamma", "log-normal"); documented bounds hold exactly (φ = 10
  refuses ρ = −0.05); the same column dtype on every supported pandas.

## D-074 · 2026-12-12 · Numerics of claim sizes and amounts

- **Decision:**
  - The gamma body uses `gammaincinv(κ, u)/κ` as the spec says (not the
    closed form −log1p(−u) for κ = 1); it is monotone only up to rounding:
    consecutive keys can be out of order by a few ulps (up to 8 measured,
    for u between about 0.3 and 0.8), documented and tested as such
    (tolerance 1e-14 relative).
  - E[Θ^ρ]: with a = 1/φ, log E = (a + ρ − ½) log1p(ρφ) − ρ + c(a + ρ) −
    c(a) with eight Stirling terms when min(a, a + ρ) ≥ 10, else
    `gammaln(a + ρ) − gammaln(a) + ρ log φ`; checked against a 40-digit
    reference to 3·10⁻¹⁵.
  - The amount is evaluated as (μ⁰_i · Y(u)) · (Θ_i^ρ / E[Θ^ρ]) in this
    order; the frailty factor is not applied when φ = 0 or ρ = 0. A
    non-finite or non-positive amount raises `ValueError`, not a warning.
  - The functions of `insbench.claims` validate what their mathematics needs
    (ρφ > −1, α > 1 without the upper bound 20, p ≤ ½); knob ranges and the
    cross-constraint are enforced by `config`. `keys_to_uniforms` is public.
  - `sample_frailty` is the one place that draws Θ; `sample_claim_counts`
    calls it, and `make_task` calls it again for the amounts (the same
    values from the same stream, one extra gamma draw of length n).
- **Alternatives:** the closed-form exponential quantile (faster, but the
  family code would differ from the general shape); `scipy.special.poch`
  for E[Θ^ρ] (less accurate for tiny φ); passing Θ out of
  `sample_claim_counts` (changes a v0.1 signature).
- **Rationale:** the truth constants must be accurate to 10⁻¹³ for every
  valid knob; a fixed evaluation order makes the amounts reproducible to the
  last bit on one platform; validation that follows the mathematics keeps
  the functions usable outside the knob box (tests, extreme checks).

## D-075 · 2026-12-12 · Implementation of the severity world

- **Decision:**
  - The component classes of the frequency (`LinComponent`, `SmoothShape`,
    `StepShape`, `NonlinComponent`, `InterComponent`) gain a last field
    `target`; the builders take `target=` and pick the stream root and the
    directions from it. `target` is written to the description only for the
    severity, so frequency descriptions keep their v0.1 layout.
  - Components check their directions (linear signs, smooth and step shapes)
    when constructed, for the frequency too: a hand-edited description with
    a wrong direction is now refused. No generated world changes.
  - The helpers shared by `world` and `severity` (guarded exponential,
    combination, log-mean-exp, shares, main-effect summaries) moved into
    `insbench.components`; the sparse additive-design factorisation of
    D-063 is cached on the reference sample and shared by the two truths.
  - `SeverityWorld` holds the world's `Knobs`; its description omits them
    and `World.from_dict` passes them in. The claim-size constants stored in
    it must equal those of `insbench.claims` (exactly for κ, σ and 1 + ρφ,
    to a relative 10⁻¹² for x_m, m and E[Θ^ρ]).
  - γ₀ uses log-mean-exp with weights eλ/max λ (the same value as eλ, without
    overflow); the frequency part is built first and the severity part
    after it, on the same reference sample.
  - The reference statistic `corr_log_lambda_log_mu` is 0.0 when log λ or
    log μ is constant on R (valid knobs such as `target_freq` 1 with a tiny
    `signal_strength`), instead of the NaN of a division by a zero sd.
- **Alternatives:** separate severity component classes (duplicated code and
  tests); validating directions only for severity (a frequency description
  could still state a direction the truth does not have).
- **Rationale:** one code path for both truths, a frequency that stays bit
  for bit as in v0.1 (checked against the v0.1 snapshots and a direct
  comparison on 12 configurations), and descriptions that cannot claim
  directions the truth does not have. Building a level-2 world takes about
  0.75 s instead of 0.43 s, within the 1 s budget.

## D-076 · 2026-12-12 · Implementation of the severity and pure-premium metrics

- **Decision:**
  - `tweedie_deviance(y, mu, p)` for p ∈ [1, 2] writes d_p = 2y^a(g(a) −
    g(b)) with a = 2 − p, b = 1 − p, g(x) = expm1(xL)/x, L = log(mu/y); the
    Taylor series of f_p (20 terms) is used for mu/y ∈ [1/e, e], expm1 or
    powers elsewhere; relative error about 10⁻¹⁵ against a 50-digit
    reference.
  - `evaluate` (frequency) keeps its v0.1 code and output: its printed
    table still starts with "insbench report:", as D-035 froze it; only the
    severity and pure-premium tables name their target in the title. This
    deviates from the first text of spec §10.7 ("`str(report)` names the
    target"), which was adjusted.
  - The severity observed deviances are per claim and NaN (printed "n/a",
    `None` in `to_dict`) when there are no claims. `claim_policy` holds
    positions within the evaluated policies; the pure premium takes the
    totals S_i.
  - `Report` validates `target`, and `power` as a pair with it (frequency
    1.0, severity 2.0, pure premium p ∈ (1, 2)); the power is stored as a
    float.
  - When the product of the totals of a concentration curve underflows
    (severity weights eλ near 10⁻³⁰⁰), both axes are scaled to the unit
    square before the area is taken; otherwise the v0.1 arithmetic is kept,
    so frequency reports do not change.
- **Alternatives:** routing the frequency through `tweedie_deviance(power=1)`
  (agrees to 10⁻¹⁴, but v0.1 results would move in the last bits); naming
  the target in the frequency title (changes a frozen output).
- **Rationale:** v0.1 reports stay identical bit for bit; the deviance is
  accurate for every ratio, so Excess is exact to rounding even for
  predictions far from the truth.

## D-077 · 2026-12-12 · Golden snapshots extended by additions only

- **Decision:** the raw-stream snapshot gains the roots `sev_lin`,
  `sev_nonlin`, `sev_inter` and `amounts`, and the primitive snapshot an
  `integers(0, 2**52)` column (the draw of the amounts); the existing
  entries are byte-identical. The informational `meta` line, which the
  golden tool writes and the tests do not compare, now records the version
  that wrote the file. The v0.1 world snapshots snapshot only `lambda_true`
  of the truth and stay byte-identical; the severity truth and the claims
  have their own snapshots (`severity_*.json`).
- **Alternatives:** restoring the old `meta` line by hand; adding `mu_true`
  and `pp_true` to the world snapshots (rewrites v0.1 files).
- **Rationale:** a byte-identical v0.1 snapshot is the acceptance of §10.10;
  separate severity snapshots pin the new data without touching it.

## D-078 · 2026-12-12 · Claims in `Dataset`, `Task` and `Card`

Amended by D-086: the claims table may have a fourth column `claim_date`,
stored after `amount`, and task datasets always carry it; card schema 3
(D-092).

- **Decision:**
  - `Dataset.claims` (spec §10.5) is validated in O(n + M): exactly the
    columns `policy_id`, `claim_id`, `amount` in any order (stored in this
    order, int64/int64/float64, fresh `RangeIndex`); integer ids; amounts
    finite and > 0; unique `claim_id`; every claim's policy in the dataset;
    `claim_count` rows per policy. Claims are refused when the dataset's
    `policy_id` repeats a value (a resample cannot carry claims; it can still
    be evaluated, since evaluation uses the task's own claims). An empty
    claims frame is accepted whatever the dtypes of its columns. Rows keep
    the given order; datasets of a task list claims in policy order, then
    `claim_id`, and equality compares row by row.
  - A task stores the amounts in policy order with offsets per policy;
    claims frames for `data`, `split` and evaluation are built on demand.
    `Task.__init__` (internal) takes `mu_true`, `claim_policy` and
    `claim_amount` as arrays. `make_task` computes `mu_true` as μ⁰ · (1 +
    ρφ), the value `World.mu_true` gives bit for bit, and always draws Θ for
    the amounts (the same values as in the counts).
  - `evaluate_severity` and `evaluate_pure_premium` map the task's claims of
    the policies of `on` to positions within `on`; a policy listed k times
    contributes its claims k times. The per-policy totals are summed in claim
    order on each call.
  - Card schema 2 (spec §10.6): the new calibration targets and achieved
    statistics are appended after those of v0.1; `observed_severity` and
    `largest_claim_share` are `null` without claims (printed `n/a`). A card
    of schema 1 is refused with a message that says how to regenerate it.
  - `Card.linear_coefficients` stays the property of v0.1 (frequency); the
    severity coefficients are the new property
    `Card.severity_linear_coefficients`.
- **Review finding (2026-12-12):** the first implementation followed the
  first text of spec §10.6 and turned `linear_coefficients` into a method
  with a keyword `target`, which broke `coefficient_recovery`, its tests and
  the notebook: a change of the public API of 0.1, which needs the owner.
  The spec was amended to the compatible variant.
- **Alternatives:** sorting user-supplied claims into the canonical order
  (silently reorders input); a `target` keyword on a new method
  (`card.coefficients(target=...)`), which would leave two ways to get the
  frequency coefficients.
- **Rationale:** the truth and the claims stay outside `X`, task datasets
  carry everything a severity model needs, evaluation cannot be fooled by a
  dataset whose claims were edited, and every v0.1 call keeps working.

## D-079 · 2026-12-13 · Implementation of `GammaGLM` and severity recovery

- **Decision:**
  - `GammaGLM` fits statsmodels IRLS (gamma family, log link) on one row per
    claiming policy, response $S_i/N_i$, `var_weights` $N_i$: the score
    equation depends on a policy's claims only through $S_i$ and $N_i$, so
    the estimates equal those of a per-claim fit (measured 2.2e-12).
  - The covariance is the sandwich clustered by policy: bread $(X^\top
    \operatorname{diag}(N) X)^{-1}$ (expected information, the IRLS
    weights), meat $\sum_i u_i u_i^\top$ with $u_i = N_i (\bar Y_i -
    \hat\mu_i)/\hat\mu_i\, x_i$, no small-sample factor; computed by QR of
    $\sqrt N X$. It equals a per-claim clustered sandwich to 1e-6.
  - When IRLS raises, does not converge in 100 iterations or gives
    non-finite estimates, `newton_gamma` computes the same maximum: Newton's
    method with Armijo step halving from least squares on $\log \bar Y$,
    stopping at a decrement below max(1e-10, 1e-20 × deviance), giving up
    (not converged, with a warning) when no step of at least 2⁻⁴⁰ lowers
    the deviance; its `n_iter` counts the steps taken. The warnings of the
    abandoned IRLS are dropped.
  - Columns non-zero only on policies without claims are left out with a
    `RuntimeWarning` and NaN covariance; levels without training policies
    behave as in §8.6.
  - `coefficient_recovery(target="severity")` also refuses amounts of
    infinite variance (`tail_prob` > 0 and `tail_alpha` ≤ 2) before any
    fit, and refuses `target="pure_premium"` (no GLM of the pure premium
    has true coefficients in the card). `target` is keyword-only for `Null`,
    `Oracle` and `coefficient_recovery`, with a "did you mean" for typos.
  - `Null.constant` is the fitted constant of every target; the v0.1
    property `rate` returns the same value. `CoefficientRecovery` gains the
    field `target` (default `"frequency"`; the frequency `str` is
    unchanged, its `repr` shows the field).
  - A runtime-checkable protocol `Model` (`fit`, `predict`) covers every
    target; `FrequencyModel` keeps its name and is a `Model`.
- **Alternatives:** statsmodels' HC0 (observed-information bread), HC2/HC3
  or a CR1 factor (none removed the small excess of the mean Wald statistic
  on tuning worlds 100–199: 40.67, 40.11, 40.43, 40.19 against df 39); one
  row per claim with `groups=`; keeping the `RuntimeError` when Fisher
  scoring fails; a p-value under infinite variance.
- **Rationale:** the bread matches `PoissonGLM` and §8.4. Fisher scoring for
  the gamma family with log link has no step control and failed on valid
  knobs (`tail_alpha` 1.01–1.2; `target_sev` 1e9 with `sev_signal_strength`
  3 at level 2); the log-likelihood is strictly concave in the linear
  predictor, so damped Newton reaches the same maximum from any start. The
  normal path is the spec's IRLS, and no acceptance world falls back. With
  infinite-variance amounts the Wald statistic has no chi-squared limit
  (measured p 1e-13 to 1e-72 on tuning worlds 0–2); a refusal added before
  release can be relaxed later, one added after could not.

## D-080 · 2026-12-13 · `LightGBMTweedie` in the unit severity / frequency

- **Decision:** amounts are measured in the unit $c = \sum S \sum e /
  (\sum N)^2$ (severity over frequency) of the training data: label $S/(e
  c)$, weight $e$, `init_score` $2 \log(\sum N/\sum e)$, predictions
  multiplied by $c$. The variance power 1.5 is fixed (not a
  hyperparameter); the features, encoding and hyperparameters are those of
  `LightGBMPoisson`, through a shared private base class. Spec §10.8 is
  amended from the first recipe (label $S/e$, `init_score` $\log(\sum S /
  \sum e)$).
- **Review finding (2026-12-13):** the first rationale ("unit c scores
  best") holds only against the alternatives tried; a reviewer found a fixed
  unit with about 7 times smaller hessians scoring higher still, which is
  the unit acting as a regularisation knob. The decision rests on the two
  arguments below, not on a Score. The hessian statement is about the
  expected hessian: LightGBM's Tweedie hessian depends on the label (at
  power 1.5 it is $e(0.5\,y\,pp^{-0.5} + 0.5\,pp^{0.5})$), so for a
  claim-free policy it is half its expectation.
- **Alternatives:** the first recipe; normalising by the base pure premium;
  scaling `min_sum_hessian_in_leaf` and `lambda_l2` with the currency; a unit
  picked by Score (tuning).
- **Rationale:** (1) a benchmark model with fixed hyperparameters must not
  depend on the unit of money: the Tweedie loss of amounts multiplied by $k$
  is $k^{0.5}$ times larger while `min_sum_hessian_in_leaf` and `lambda_l2`
  are absolute, so with the first recipe the same world scored 0.59–0.71,
  0.70–0.77 and 0.70–0.77 at `target_sev` 1e-6, 2 000 and 1e9 (level 1,
  100 000 policies). In unit $c$ predictions agree to 1e-9 when all amounts
  are multiplied by 1e-9 or 1e9. (2) In unit $c$ the expected starting
  hessian of a policy is its expected number of claims, the scale on which
  the shared hyperparameters were set for `LightGBMPoisson` (D-044); LightGBM
  multiplies the Poisson hessian by $e^{0.7} \approx 2$
  (`poisson_max_delta_step`), so the two agree up to that factor, which is
  kept rather than tuned away. With these hyperparameters the model fits
  noise on small portfolios (median Score −5.25, −3.12 and −10.05 at 10 000
  policies at levels 0, 1, 2 on `dgp_seed` 0–4; spec §11).

## D-081 · 2026-12-13 · Command line details

- **Decision:**
  - Standard-library `argparse` (D-070) with `allow_abbrev=False` and `prog`
    fixed to `insbench`, also under `python -m insbench`. `main(argv)`
    returns the status and never exits itself; parse errors print one line,
    `<prog>: error: <message> (see <prog> --help)`, with `<prog>`
    `insbench` or `insbench generate`.
  - Checks run in the order: arguments, `--set` syntax, the knob, size and
    seed validation `make_task` runs first, pyarrow, the output targets;
    then generation and writing. Bad arguments give status 2 even when the
    output also conflicts, and conflicts are found before the costly
    generation.
  - Status 0 success (one summary line on stdout), 1 output problems
    (existing files without `--overwrite`, write errors, a missing or too old
    pyarrow, `MemoryError`), 2 invalid arguments or knobs, 130 Ctrl-C.
  - `--set` takes one or more `KEY=VALUE` items and can be repeated; the
    value goes through `json.loads` and stays a string otherwise; knob names
    and values are left to the core's validation (one source of messages,
    "did you mean").
  - CSV: `to_csv(index=False, lineterminator="\n", encoding="utf-8")`, floats
    as their shortest repr, categories as labels, `card.json` with LF and a
    final newline. Floats read back exactly with a correctly rounding reader
    (Python `float`, `pandas.read_csv` from pandas 3.1 on, which deprecates
    `float_precision`, or with `float_precision="round_trip"` before); the
    default parser of pandas before 3.1 is not correctly rounding (up to
    about 1e-12 relative, inside invariant 1's 1e-10).
  - All-or-nothing writes: hidden temporaries next to the targets, renamed
    only when all four are complete; with `--overwrite` the old files are
    moved aside and restored if a rename fails; on any failure, Ctrl-C
    included, temporaries and created directories are removed. A hard kill
    between the four renames can still leave a mixed set.
  - Missing directories of `--out` are created like `mkdir -p` (on POSIX
    `missing/../data` also creates `missing`; Windows resolves `..` first);
    the walk up the parents ends at the drive or share, so a missing drive
    or unreachable share is status 1, not a hang (review finding of
    2026-12-13). After a successful run a warning names tables of the other
    format left in DIR, since `card.json` is shared between formats.
  - `insbench levels` prints one block per level (every column of
    `list_levels()`, wrapped at 88 characters), since the table on one line
    per level was 614 characters wide.
  - The `parquet` extra is `pyarrow>=22.0.0`, the first release with wheels
    for Python 3.11–3.14 on Linux, macOS and Windows.
- **Alternatives:** argparse's default usage block and `SystemExit`; calling
  `make_task` first so its validation is the only one; status 2 for a missing
  pyarrow; strict JSON values; `float_format="%.17g"`; direct writes or
  per-file `os.replace` without backups (a mixed old/new set when a rename
  fails, e.g. a file open in Excel on Windows).
- **Rationale:** a testable `main`, one-line errors as §10.9 asks, scripts
  that do not break when an option gains a prefix-sharing sibling, status 2
  reserved for errors fixed by changing the command, the shortest exact
  text, and no partial set of files in the realistic failure cases.

## D-082 · 2026-12-13 · Realism report (`benchmarks/realism.py`)

- **Decision:** the report describes generated portfolios against the
  targets of calibration.md: four severity settings at every level (the
  defaults; the two tail settings of §10.10; `heavy_tail`, gamma with
  `tail_prob` 0.05, α 1.5, ρ 0), tuning worlds `dgp_seed` 0–19 with `seed` =
  `dgp_seed` and 200 000 policies by default. Acceptance worlds are refused
  (parser and `run`). Statistics are computed on all policies; spreads and
  the correlation of the truth are unweighted over policies (the card's
  convention), quantiles are type 7, large-claim shares use the ⌈M/d⌉
  largest claims. Beside corr(N, S/N) it reports the feature-adjusted
  corr(N, S/(N μ)) and the multi-claim relativity, whose expectation
  $(1/\varphi + 1 + \rho)/(1/\varphi + 1)$ is known. Rows record the
  insbench and numpy versions, and the summary refuses a file that mixes
  versions. Only the standard library, insbench and scipy (a core
  dependency of insbench) are imported.
- **Alternatives:** `seed` 0 for every world; a warning instead of refusing
  acceptance worlds; exposure- or claim-weighted spreads; only the raw
  count-size correlation; free `--overrides`.
- **Rationale:** the report informs calibration, so under D-023 it must not
  touch acceptance worlds. The raw correlation is positive even at ρ = 0,
  because log λ and log μ share features; the adjusted correlation and the
  relativity show the dependence knob itself. Fixed named settings keep the
  tables of calibration.md stable and comparable with the acceptance
  protocol. `run` refuses to append to a file written by other versions
  (exit 1), since resuming after a generator change would mix two
  generators in one table; the guard keys on `insbench.__version__`, which
  is why the version moves to 0.2.0.dev0 on this stage. The summary gives
  the mean ± standard error of the multi-claim relativity next to its
  median, because the median of this skewed ratio sits below its mean.

## D-083 · 2026-12-13 · Acceptance tests and benchmarks for v0.2

- **Decision:**
  - The level tables of the acceptance tests generate each world once and
    score Null and Oracle for every target; at level 0 they fit one
    `GammaGLM` on the training part of `split("random", 0.2)` and pass it to
    `coefficient_recovery` (the default split, so the same p-value).
  - Null floors for severity and pure premium: −0.05 (and Score < 0), argued
    as D-047 from tuning worlds 0–9: the floor needs a relative error of
    the constant of 6.6 % (severity) or 10 % (pure premium, with a
    precondition sd log `pp_true` ≥ 0.45 on R), more than 5 sd.
  - The frequency-invariance check runs at levels 0–2 on 200 000 policies
    (`dgp_seed` = `seed` = 1000) for each of the six knobs alone and all six
    together, and also asserts that the amounts changed (and that they did
    not for `tail_alpha` alone, unused while `tail_prob` is 0), so it is not
    vacuous.
  - `score_table.py --targets` and `learning_curves.py --target`: frequency
    fields and frequency-only summaries are unchanged (byte-identical on the
    same rows); other targets use `"<target>/<model>"` keys, products of a
    frequency and a severity model are named `"A x B"` and reuse their
    factors' predictions; resume keys include the targets and models, and
    lines written before count as frequency lines. Learning curves of
    severity and pure premium show the median number of training claims in
    place of ceilings (§11).
- **Alternatives:** a separate severity row (each world generated twice);
  a fixed −0.10 floor for the pure premium; nested dicts per target; several
  targets per learning-curve run.
- **Rationale:** each world is paid for once, every floor has a written
  power argument, and existing result files stay readable and resumable.

## D-084 · 2026-12-15 · Weights of the vehicle-model and postcode effects; hc columns in the reference sample — owner-approved

Amends D-056.

- **Decision:**
  - Two new truth knobs, `vehicle_model_weight` (w_vm) and `postcode_weight`
    (w_pc): real, default 0.0, valid [0, 4], nominal weights on the scale of
    `weights`. `weights` stays the three-tuple (lin, nonlin, inter) whose sum
    must be within 1e-9 of 1, so the five nominal weights sum to
    1 + w_vm + w_pc and the overview's level-3 row 0.3 / 0.3 / 0.4 holds
    literally. The overview's "Σ_k w_k = 1" is amended to the three base
    weights, and its knob table gains the two weights.
  - η = Σ √w_k z_k over the components with w_k > 0, in the combine order
    `lin`, `nonlin`, `inter`, `vehicle_model`, `postcode`; η̃ = η / sd_R(η);
    log λ = β₀ + s·η̃. `signal_strength` stays the sd of log λ on R, and β₀
    keeps its closed form, so `target_freq` holds exactly on R. A part with
    weight 0 is not evaluated and creates no stream (D-024), so levels 0–2
    are bit-identical. The sd of each hc effect in log λ on R is exactly
    s·√w_k / sd_R(η); both factors are in the card.
  - Cross-constraints (`ValueError`, after the other checks):
    `vehicle_model_weight` > 0 requires `n_vehicle_models` > 0, and
    `postcode_weight` > 0 requires `n_postcodes` > 0. A count > 0 with
    weight 0 is valid: the column is then a redundant feature (D-092).
  - The reference sample R gains `vehicle_model` (stream
    `ref/vehicle_model`) iff `vehicle_model_weight` > 0, and `postcode`
    (stream `ref/postcode`, at d = 1 with R's own density draw) iff
    `postcode_weight` > 0. Its ten base columns and its exposure stay
    bit-identical to v0.2 for every knob value. R depends on `dgp_seed`,
    `n_ref` and the counts that define the hc columns of the truth, never on
    portfolio knobs; the values of the weights, of `concept_drift` and of
    `inflation` do not change it. Signature (internal):
    `reference_sample(dgp_seed, *, n_ref, n_vehicle_models=0,
    n_postcodes=0)`. hc levels absent from R are allowed: every effect is
    defined for every level by the world's draws.
- **Alternatives:** a five-entry `weights` summing to 1 (changes the type of
  a public knob, `list_levels()` and the card at levels 0–2; a three-entry
  override at level 3 would silently remove the hc effects; contradicts the
  overview's level-3 row); fixed-sd terms outside the normalised η
  (`signal_strength` would no longer be the sd of log λ, and Excess(c*), the
  Score's yardstick, would grow with them); hc deviations inside `lin`
  (their size tied to `w_lin` and to the composition of `lin`, not tunable
  without changing `lin` for every feature).
- **Rationale:** the owner's decision of 2026-12-15. Each effect gets its own
  size knob; the shares measure it like the other components (D-097); the
  level-3 world nests the level-2 world of the same `dgp_seed` (the same
  z_lin, z_nonlin and z_inter, renormalised, with β₀ recalibrated); and R
  still depends only on the truth (the principle of D-056): a count whose
  weight is 0 adds nothing to it.

## D-085 · 2026-12-15 · Level-3 acceptance criteria — owner-approved

- **Decision:** in each world `dgp_seed` 2000–2019 with `seed` = `dgp_seed`
  (D-090), at the level-3 preset, 200 000 policies, `split("random", 0.2)`,
  models fitted on the training part with their defaults and scored on the
  test part:
  - L3.1: `PoissonGLMM()` (`spatial=True`) has a higher Score than the flat
    `PoissonGLM()` in at least 18 of the 20 worlds (the roadmap criterion
    as written);
  - L3.2: `PoissonGLMM()` has a higher Score than `PoissonGLM()` fitted and
    scored on the same parts without the columns `vehicle_model` and
    `postcode` (dropped from `X` before `fit` and `predict`, so the v0.2
    statsmodels path runs), in at least 18 of the 20 worlds;
  - L3.3: in every world, `shares["vehicle_model"] + shares["postcode"]` ≥
    0.08: the exact shares of Var_R(log λ) from the world's reference
    statistics, read from the card (D-097);
  - frequency: on 1 000 000 policies at level 3 (`dgp_seed` 2000, `seed`
    2000), ΣN/Σe within ±2 % of `target_freq`, as in §9;
  - the unchanged-data checks of spec §12.12; the criteria of §9 and §10.10
    still hold on 1000–1019.

  Learning curves of the flat `PoissonGLM`, `PoissonGLMM`, `PoissonGLM`
  without the hc columns, `PoissonGAM` and `LightGBMPoisson`, and
  `PoissonGLMM(spatial=False)` against `spatial=True`, are reported, not
  criteria.
- **Implementation (2026-12-16):**
  - `tests/test_acceptance.py` generates each level-3 world once and fits the
    flat `PoissonGLM`, `PoissonGLMM()` and `PoissonGLM` without the hc
    columns, and scores `Null` and `Oracle`. Warnings are recorded, not
    raised: the D-045 `RuntimeWarning` of the flat GLM (postcodes without
    training claims) is expected, and any other warning or exception fails
    a separate test, so the criteria tests still print the whole table. The
    Null floor −0.05 and Oracle = 1 also apply at level 3, whose
    `signal_strength` 0.6 meets the floor's precondition of at least 0.3
    (D-047).
  - Every v0.3 acceptance test (level 3, the unchanged-data table, drift)
    carries the marker `v03_acceptance` and runs only with `--runslow
    --runv03`, and the drift criterion also with `--rundrift` (D-107).
  - `benchmarks/score_table.py` and `learning_curves.py` name the
    diagnostic rows `PoissonGLM-nohc` (`vehicle_model` and `postcode`
    dropped from `X` of both parts) and `PoissonGLMM-iid`
    (`PoissonGLMM(spatial=False)`), following the suffix pattern of the
    first.
- **Alternatives:** L3.1 alone: at these cardinalities the flat GLM loses so
  much of the Score that L3.1 is a foregone conclusion (spec §11); a public
  ceiling with nested hc indicators as the definition of the level (D-097).
- **Rationale:** the owner's decision. L3.1 certifies that the hierarchy is
  learnable and that the baselines work. In L3.2 the two models have
  identical fixed parts, so the gap is the gain from the two hc effects
  alone; it is the informative comparison. L3.3 certifies the level from the
  truth on R, without sample noise, as the ceilings do at levels 0–2
  (D-057).

## D-086 · 2026-12-15 · Dates always generated, outside `X`; the truth is a period average — owner-approved

Amends hard invariant 4 of the overview, and D-078 (the claims table gains
`claim_date`).

- **Decision:**
  - Every task draws a start date per policy and a claim date per claim, at
    every knob value (streams `timeline/start` and `claim_times`, D-093).
    Dates are never columns of `X`. `Dataset` gains the optional last field
    `start_date` (one-dimensional, `datetime64[D]`, no NaT; `None` for
    user-built datasets), so positional calls of v0.2 keep working; the
    claims table gains an optional fourth column `claim_date`;
    `Dataset.to_frame()` and the policies table of the CLI append
    `start_date` after `claim_count`. `start_date` is a reserved column name
    of `X`. The truth table keeps its columns. Datasets of a task always
    carry both dates.
  - Under concept drift or inflation, `lambda_true` is the expected annual
    frequency given the features and the policy's period (start date and
    exposure), its average over the period; `mu_true` is the claim-weighted
    mean severity over the period; `pp_true` is their product. At ζ = r = 0
    they are the v0.2 values bit for bit. Hard invariant 4 ("the expected
    annual frequency given the features") is amended accordingly.
  - At the default knobs every v0.2 output is unchanged except these
    additions: `X`, exposure, λ, `mu_true`, `pp_true`, the counts, the three
    v0.2 columns of the claims table, the amounts and the random split are
    bit-identical, and every golden file is byte-identical except
    `rng_raw_streams.json`, which gains entries (D-077).
- **Alternatives:** dates as columns of `X` (changes `X` and every baseline
  at the default knobs: `extra_numeric_columns` would add an integer date
  linearly to `PoissonGLM` and as a spline to `PoissonGAM`, and a
  `datetime64` column makes the LightGBM encoder raise `TypeError`; the
  benchmark would measure date handling rather than robustness to drift;
  freMTPL2 has no date feature); dates only when a time knob is non-zero (no
  out-of-time split, and so no placebo, at the defaults; the output schema
  would jump at a knob value just above 0); the rate fixed at the start date
  as the truth (a calendar trend would act half a period late).
- **Rationale:** the owner's decision of 2026-12-15. Default data, baselines
  and golden files stay as they were; the out-of-time split is always
  available, with a stationary placebo at the defaults (D-106). With the
  period average, E[N | x, start, exposure] = e·`lambda_true` holds exactly,
  so the identity of §8.1 holds with no change to `metrics` and `Oracle`
  scores 1 on both splits (spec §12.8).

## D-087 · 2026-12-15 · Renewals and cancellations deferred — owner-approved

Amends D-021 (its remark on exposure depending on features in v0.3).

Amended by D-157 (2026-12-17) in timing only: v1.0 has no renewals and no
cancellations either; both stay deferred beyond 1.0 (D-128: renewals go to
a post-1.0 experience-rating track). Within major 1 they can enter only as
knobs whose defaults leave every earlier output bit-identical (D-176,
D-177).

- **Decision:** v0.3 has no renewals and no cancellations. Every row stays
  an independent policy period, and exposure stays the draw of §4.5,
  independent of the features and of the start date. v0.4 or later may add
  them.
- **Alternatives:** renewals with a persistent frailty and a claim-driven
  bonus-malus, or rows linkable to a holder (breaks the oracle: given the
  history E[Θ | x] ≠ 1, so a credibility predictor beats λ, and fitted
  models correlate with the test claims); renewals with a fresh frailty per
  period and deterministic ageing (keeps λ exact, but adds little, changes
  the meaning of `n_policies`, the prefix order and exposure, and needs a new
  knob); a truth defined as the conditional mean given the observed history
  (depends on the split, no closed form).
- **Rationale:** the owner's decision. Rows stay independent given their
  observables (x_i, start day, days at risk): no holder id, no claim-driven
  feature. So Excess remains the expected excess observed deviance under the
  random and the out-of-time split (spec §12.8). Only oracle-safe forms are
  possible later (a fresh frailty per period, no claim-driven feature, no
  holder id, a cancellation hazard depending on x and τ only). The
  overview's exposure row ("cancellations and dates from v0.3") and D-021
  are amended accordingly (spec §11).

## D-088 · 2026-12-15 · A public `postcode_table` — owner-approved

- **Decision:** `insbench.postcode_table(n_postcodes)` (in
  `insbench.__all__`) is a pure function that returns a new
  `pandas.DataFrame` on every call: one row per label in label order, a fresh
  `RangeIndex`, the columns `postcode` (categorical with all n labels),
  `region` (categorical R01–R20), `x`, `y` (float64, in units of
  √(country area)) and `col`, `row` (int64). `n_postcodes` is validated like
  the knob but must be in 200…5000 (`ValueError` for 0, `TypeError` for a
  wrong kind). Coordinates are never columns of `X` and are not stored in
  the card: the table is rebuilt from `n_postcodes`. `insbench generate`
  writes `postcodes.<ext>` when `n_postcodes` > 0, whatever
  `postcode_weight` is. A model whose `fit` sees only a `Dataset` finds n as
  the length of the category list of `postcode`.
- **Alternatives:** coordinate columns in `X` (realistic and no API change,
  but they duplicate a function of `postcode` in every row, and
  `PoissonGLM` and `PoissonGAM` would silently add them as linear or spline
  terms at level 3); a method `Task.postcodes()` (not reachable from
  `fit(Dataset)`); labels that encode the grid position (string parsing, and
  coordinates would leak into a categorical).
- **Rationale:** the owner's decision. `X` stays what an insurer records;
  users and baselines (`PoissonGLMM` uses the grid adjacency only) can join
  the geometry when they want it, from one small pure function.

## D-089 · 2026-12-15 · Flat `PoissonGLM`, new `PoissonGLMM`, unchanged `GammaGLM` — owner-approved

Amends D-072: `GammaGLM`'s design is no longer that of `PoissonGLM` when `X`
has hc columns.

- **Decision:**
  - `PoissonGLM` (and `PoissonGAM`, "the same GLM with B-splines") one-hot
    encode `vehicle_model` and `postcode` whenever these columns are in `X`,
    whatever their truth weight (the flat GLM), and then fit with the sparse
    engine of D-099. Without them the v0.2 statsmodels path runs unchanged,
    so every baseline gives the v0.2 results bit for bit at levels 0–2.
  - A new public baseline `PoissonGLMM(*, spatial=True)` with random effects
    for vehicle models and postcodes, frequency only (D-100).
  - `GammaGLM` keeps its v0.2 design and ignores both hc columns (they are
    not numeric), which deviates from D-072's "design of `PoissonGLM`".
  - No baseline reads the start dates, the claim dates or the coordinates.
- **Alternatives:** moving every Poisson regression to the sparse engine (one
  code path, but level 0–2 Scores and Wald p-values would change in the last
  digits); a flat `GammaGLM` with the hc blocks (about 2 400 one-hot columns
  on about 9 000 training claims, expected to score far below `Null`, spec
  §12.10); a penalised gamma model (not in v0.3, spec §11).
- **Rationale:** the owner's decision. The flat GLM is the roadmap's
  one-effect-per-level reference, the GLMM the shrinkage model the level is
  meant to reward, and the unchanged paths keep the accepted results of v0.1
  and v0.2.

## D-090 · 2026-12-15 · Fresh acceptance worlds for v0.3 — owner-approved

Extends D-023 and D-058.

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): the
reading of this entry that D-107 and D-140 use (the noise sd from
`dgp_seed` 0 with `seed` 1–20, neither acceptance worlds nor acceptance
seeds) is confirmed.

- **Decision:** the v0.3 criteria (level 3, the frequency check at level 3,
  the unchanged-data checks and drift) are checked on fresh pre-registered
  worlds `dgp_seed` 2000–2019 with `seed` = `dgp_seed`. The criteria of v0.1
  and v0.2 stay on 1000–1019 and must still hold. Presets and drift
  settings are tuned on `dgp_seed` 0–99 with `seed` 0. The single exception
  is the noise estimate of the drift tuning rule, `dgp_seed` 0 with `seed`
  1–20, which are neither acceptance worlds nor acceptance seeds (D-107);
  the owner is asked to confirm this reading (spec §11).
- **Record:** during the design, toy probes looked at worlds 1000–1019: the
  model-effect toy at 1000–1019, the drift toys at 1000–1006 and a flat-GLM
  separation probe at 1000–1002. That is why fresh worlds are used. During
  the implementation, one v0.2 acceptance test
  (`test_severity_knobs_leave_the_frequency_unchanged`, levels 0–2) ran once
  on `dgp_seed` 1000 through a too-wide `-k` selection: a data-invariance
  check that fits and scores no model; it passed. No v0.3 choice used it.
- **Implementation (2026-12-16):** `benchmarks/realism.py` refuses worlds
  2000–2019 as it refuses 1000–1019, and an acceptance seed as `--seed`.
  `score_table.py`, `learning_curves.py` and `drift_table.py` refuse a
  sample seed in 1000–1019 or 2000–2019 unless it equals the `dgp_seed` of
  every world run (exit status 2, nothing generated); on acceptance worlds
  `drift_table.py` runs only the protocol (no seed range, overrides, level
  trend or `--proxies-only`).
- **Alternatives:** keeping 1000–1019 for the v0.3 criteria.
- **Rationale:** the owner's decision; honest tests (invariant 9, D-023).
  Under D-058 a portfolio is a function of its sample seed, so the tools
  refuse acceptance seeds as well as acceptance worlds.

## D-091 · 2026-12-15 · Constants of v0.3 without a source are provisional — owner-approved

Amended by D-177 (2026-12-17, the owner's freeze decision): the constants
this entry calls provisional are frozen for major 1 as they stand; their
status in `docs/calibration.md` becomes "frozen, no source", with a line
in `docs/limitations.md`. "Provisional" no longer means that a minor
release may change them: a change of generated data is a major release
(D-176).

- **Decision:** every constant of v0.3 without a source is marked *(prov.)*
  in the spec and in calibration.md, which lists candidate sources: the Zipf
  exponent 1, the Webster allocation with at least 2 models per brand and
  the model count; the copula ρ 0.95, the size tilt 0.5, the Matérn 3/2
  family, the nugget 0.1, `spatial_range` 0.15 and `n_postcodes` 2000; the
  two weights; the covariate-drift rates, the level trend κ and the
  inflation settings. The thresholds of the tuning rules (the L3.2 gap of
  0.01, the drift screen's 0.02 and the 4 sd of its confirmation) are
  provisional as well. The level-3 preset and the drift settings are tuned
  on `dgp_seed` 0–99 only (D-098, D-107); tuning fixes a value against the
  criteria, it does not give it a source.
- **Rationale:** the owner's decision. AGENTS.md requires the owner's
  approval for calibration numbers without a source, and the mark keeps
  them visible until a source is found (spec §11).

## D-092 · 2026-12-15 · Knobs, columns and card of v0.3

Amends D-060 (schema version 3).

- **Decision:**
  - Eight knobs are appended to `KNOB_NAMES` after `freq_sev_dependence`, in
    this order, each with a default that switches it off:
    `n_vehicle_models` (0, or an integer in 24…2000), `vehicle_model_weight`
    ([0, 4], 0.0), `n_postcodes` (0, or an integer in 200…5000),
    `spatial_range` ([0.02, 0.5], 0.15, prov.), `postcode_weight` ([0, 4],
    0.0), `covariate_drift`, `concept_drift` and `inflation` ([0, 1], 0.0).
    Coercion follows §5.7: the counts accept Python and numpy integers and
    floats with an integral value (`1e3`); `bool`, strings, NaN and
    infinities are rejected. The message of a count names both parts of its
    range (`n_vehicle_models must be 0 or an integer from 24 to 2000, got
    23`). The values are checked after those of §5.7 and §10.1: the six real
    knobs in knob order, then the two counts, then the two cross-constraints
    (D-084). `spatial_range` is always validated and recorded but used only
    when the postcode component is built, like `tail_alpha`. The new
    `Knobs` fields have no dataclass defaults, like the old ones.
  - `FUTURE_KNOBS` keeps only the four data-quality knobs of v0.4; examples
    that use a knob of a later version switch from `inflation` to
    `missing_rate`. `list_levels()` gains eight columns (the counts `Int64`,
    the others `float64`), row 3 holds the level-3 preset and is available,
    and level 4 raises `NotImplementedError` naming 0.4.
  - Columns of `X`: the ten base features, then `vehicle_model` iff
    `n_vehicle_models` > 0, then `postcode` iff `n_postcodes` > 0, then
    `aux_*`. The ten base columns keep their positions for every knob value.
    Both new columns are unordered pandas categoricals whose category lists
    depend on a knob (no code may depend on the code dtype pandas chooses);
    they form `portfolio.HIGH_CARDINALITY_FEATURES` and enter none of
    `FEATURES`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `CATEGORIES` or
    `DESIGN_COLUMNS`, so `lin`, X_lin, the ceiling classes and the card's
    linear coefficients stay as in v0.2.
  - A hc column whose weight is 0 is a redundant feature, like `aux_*`:
    present in `X`, read by no component, absent from R, neither required nor
    validated by the world. The flat `PoissonGLM` still one-hot encodes it
    (D-099).
  - Card schema 3 (spec §12.11): the 24 knobs; `feature_dag` entries for
    `vehicle_model` and `postcode` (when present) and `start_date` (always),
    and the drift rules of the drifting features; five component keys in the
    frequency and severity worlds; `world["timeline"]`; five shares; the hc
    and date statistics appended to `calibration["achieved"]`. Cards of
    schema 1 and 2 are refused with one sentence per old schema that says
    what it lacks and how to regenerate it (D-060, D-078 precedent).
- **Alternatives:** dataclass defaults for the new `Knobs` fields (older
  constructor calls would keep working, but nothing outside the
  configuration builds `Knobs`, and the preset table holds every value); the
  six new real knobs in the interval table of §5.7 (they would be checked
  before the checks of §5.7 and §10.1); one generic message for every older
  card schema; a lossless upgrade of schema-2 cards that fills the eight
  defaults (possible, since v0.3 at the defaults reproduces v0.2 bit for
  bit; an amendment of D-060 for the owner, spec §11).
- **Rationale:** at the defaults every v0.2 call and output keeps working, and
  the presets of levels 0–2 gain eight keys and nothing else. A redundant hc
  column costs nothing in the truth and is a realistic nuisance a model has
  to learn to ignore. The schema version is raised because keys changed
  their meaning (D-060).

## D-093 · 2026-12-15 · Streams of v0.3

- **Decision:**
  - New roots are appended to `insbench.rng.STREAMS`, in this order: world
    roots `highcard`, `sev_highcard`, `spatial`, `sev_spatial`, `drift_lin`,
    `drift_nonlin`, `drift_inter`; sample roots `timeline`, `claim_times`.
  - Sub-streams, without registry entry: `features/vehicle_model`,
    `features/postcode`, `features/couple_postcode` (only when 0 < d < 1),
    `features/ghost_density` (only when d < 1), `ref/vehicle_model`,
    `ref/postcode`, `highcard/vehicle_model/b01`…`b12` and the same under
    `sev_highcard`, `spatial/field` and `sev_spatial/field`, the `drift_*`
    counterparts of the `lin`, `nonlin` and `inter` streams (for `inter` only
    `term_<kk>` of the terms the base world selected) and `timeline/start`.
  - Every stream is created only when used (D-024). Every sample generator
    makes one vectorised draw of length n, or M = ΣN for `claim_times`; each
    new world generator makes one draw. `timeline/start` and `claim_times`
    are drawn for every task. No existing stream gains or loses a draw. The
    crc32 collision test covers every root and every sub-name, old and new,
    in one set.
  - `rng_raw_streams.json` gains entries for the nine roots; its existing
    entries stay byte-identical (D-077).
- **Alternatives:** one world stream for all model effects (a brand gaining a
  model would shift the draws of every later brand); one stream per model
  (up to 2 000 `SeedSequence` initialisations for no gain over one draw per
  brand); drift streams for the hc components (they are shared by both ends
  of the drift, D-104); collision checks per key position only.
- **Rationale:** append-only roots and fresh sub-streams keep every v0.2 draw
  unchanged (invariant 2, D-008), and at the default knobs only
  `timeline/start` and `claim_times` are new. With one stream per brand and
  numpy's sequential ziggurat fill, raising `n_vehicle_models` keeps the
  first draws of every brand; the catalogue, the popularity tables and the
  centring on R still change, so no stability across values of
  `n_vehicle_models` is claimed. One global collision check is simpler and
  stricter, and no collision exists.

## D-094 · 2026-12-15 · Vehicle models nested in brands

- **Decision:**
  - The catalogue is fixed per n = `n_vehicle_models` and is the same in
    every world (D-020), built and cached by
    `portfolio.vehicle_model_catalogue(n)`. Models per brand by Webster's
    method (Sainte-Laguë) with at least 2 per brand (prov.), in integer
    arithmetic, ties to the smaller brand. Labels `f"{brand}-{k:03d}"`
    (`B03-017`), k the popularity rank within the brand; categories
    brand-major, then rank. Popularity within the brand: Zipf with exponent
    1 (`MODEL_ZIPF_EXPONENT`, prov.), the table from `1.0/l`, one sequential
    `cumsum` and one division (no `exp`, `log` or `pow`). Tests: a table
    test at n = 24, 400, 1000 and 2000 and house-monotonicity spot checks,
    no sweep over every n.
  - Sampler: one `random(n)` draw from `features/vehicle_model`, inverse CDF
    within the policy's actual brand (`searchsorted`, one call per brand), so
    the column is prefix-stable and exact on every platform given the brand.
    R uses the same sampler with `ref/vehicle_model`.
  - Nesting is a logical constraint, like `area` from `density`, not a
    coupling: the five edges of D-055 are unchanged, the model follows the
    brand actually drawn (also a brand that followed a ghost power), its
    marginal is the same at every d, and given the brand it is independent
    of every other feature, covariate drift included.
  - Component `vehicle_model` (`insbench/components/highcard.py`, built only
    when `vehicle_model_weight` > 0): χ ~ N(0, 1) per model, one
    `standard_normal(m_b)` per brand from `highcard/vehicle_model/b<bb>`,
    centred on the policy-weighted brand means on R and standardised on R
    (z_vm = std res(χ_model | D_brand), the D-063 rule applied to the
    model's parent), without saturation. On R it has mean 0 and sd 1 and is
    orthogonal to every function of the brand. Guards (`WorldError`):
    sd_R ψ ≤ 1e-4, or ψ keeping no more than 1e-6 of the variance of χ on
    R. Card block: `target`, `n_vehicle_models`, `draws`, `brand_means`,
    `mean`, `sd`; `from_dict` recomputes z_vm bit for bit and never redraws.
  - At weight > 0 the world requires the column and validates it against the
    catalogue (`ValueError` for a missing value or an unknown label). Nesting
    is not checked, as licence ≤ age − 18 is not (§4); task data are always
    nested. The brand means group R by the brand of each model, and an R
    that is not nested is refused.
- **Alternatives:** Hamilton allocation (Alabama paradox: raising n can remove
  a model from a brand) or D'Hondt (favours large brands); Zipf exponent 0.8
  or 1.2 (no source for any value; 1 is the classical law and the only one
  whose table needs no `pow`); opaque labels (real data carry the make with
  the model, and a brand-major numbering reveals the brand anyway);
  popularity drawn per world (breaks D-020 and needs a stream); a power band
  per model with a second coupling (more realistic, but confounds the model
  effect with power; deferred, spec §11); a ghost-brand coupling (would put
  a model under another brand); centring by population probabilities (not
  exactly orthogonal to the brand on R); saturated or heavy-tailed effects
  (the table is finite; no source); the model effect inside `lin` (its size
  tied to `w_lin`).
- **Rationale:** Webster's method is house-monotone and unbiased; exact
  tables make the column the same on every platform; the centring within the
  brand keeps the meaning of the brand effects of `lin` and of the
  interaction terms, and makes z_vm the deviation within the brand. The
  policy-weighted centring makes a model's effect size depend on its
  popularity rank (for B12 at 400 models the sd of z_vm is about 0.69 for
  rank 001 and 1.11 for rank 006, against 1 over the policies of R); the
  mean effect of every rank is 0. Whether to centre unweighted is an owner
  question (spec §11).

## D-095 · 2026-12-15 · Postcode geometry, the postcode copula and a sixth coupling

Amends D-055 (a sixth coupling, `postcode` ← density position).

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): this
entry's reading of the overview's "without copulas" ("copula" names a
construction, a bivariate normal thresholded per region, not a joint law
fitted to data) is confirmed, and the overview's sentence stays. The
construction, the size tilt κ_s = 0.5 and ρ_c = 0.95 are frozen for major
1 without a source.

- **Decision:**
  - Geometry (`insbench/geography.py`), a pure function of n =
    `n_postcodes`, the same in every world, cached: the country is the first
    n integer lattice cells sorted by (a² + b², −b, a), a digital disc of
    area 1 (spacing h = 1/√n) with rook neighbours; region quotas by the
    largest-remainder apportionment of n·p_r, so a postcode expects the same
    number of policies in every region before the size tilt; regions by
    recursive bisection with connectivity-checked cuts in a fixed search
    order, which is part of the data definition; urban rank by the exact
    integer distance to the region's centroid; sizes s_j = exp(κ_s
    Φ⁻¹((j + ½)/m)) with the size tilt κ_s = 0.5 (prov.); labels `P%05d`
    region by region, the capital first. Valid n: 0 or 200…5000.
  - Sampler (after `density`): U* = ρ_c Z + √(1 − ρ_c²) ε with ρ_c = 0.95
    (prov.), Z the latent standard normal of the policy's density draw, ε
    from `features/postcode`, compared with the region's thresholds
    t_{r,j} = Φ⁻¹(S_j / S_{m−1}). U* uses IEEE basic operations only (`rho
    * rho`, the square root computed once as a Python float), so a postcode
    can flip between platforms only within an ulp of a threshold, the class
    of the inverse CDFs of brand and fuel.
  - Sixth coupling (the D-055 pattern): a policy uses its own Z iff u_i < d
    (`features/couple_postcode`, drawn iff 0 < d < 1), otherwise a ghost Z'
    (`features/ghost_density`, drawn iff d < 1). R draws its postcodes at
    d = 1 from `ref/postcode` with its own Z. The postcode always lies in
    the policy's actual region.
  - In the DAG the postcode has the parents `region` and the latent Z of
    `density`, with a fixed conditional distribution that `feature_dag`
    records.
- **Alternatives:** a square or rectangular grid (n restricted to squares, or
  a country with a notch); an irregular point set or a real map (dense
  Cholesky instead of the FFT, data and licensing, randomness outside the
  two seeds); plain coordinate bisection (disconnected regions); Voronoi
  cells, region growing or Hilbert-curve segments (sizes or contiguity not
  guaranteed); region areas proportional to Pr(r) over the median density
  (urban regions would get about one cell); kernel weights over the
  region's postcodes given the observed density (inexact shares, and a
  marginal that changes with d and with the density clip); a postcode
  independent of density given the region (urbanity inconsistent with
  density).
- **Rationale:** integer geometry is exact on every platform. Since Z^used ~
  N(0, 1) independently of the region, Pr(postcode j | r) = π_{r,j}
  exactly at every d; within a region corr(Z, U*) = d·ρ_c, so urban
  postcodes hold the dense policies. Using the latent Z, not the observed
  density, keeps the postcode marginal unchanged under a ghost region, the
  clip at 30 000 and covariate drift (D-103). The bisection succeeds for
  every n in 200…5000 and fails for 18 values of n in 100…125, hence the
  lower bound 200 (R20 gets at least 4 postcodes). The overview says
  features are sampled "without copulas": here "copula" names a
  construction (a bivariate normal thresholded per region), not a joint law
  fitted to data; the owner is asked to confirm this reading (spec §11).

## D-096 · 2026-12-15 · The spatial field and the `postcode` component

- **Decision:**
  - Covariance: Matérn 3/2 (prov.) plus a nugget ν = 0.1 (prov.), variance
    1, range ℓ = `spatial_range` in units of √(country area): C(δ) = (1 −
    ν)(1 + √3 δ/ℓ) e^(−√3 δ/ℓ) + ν·1[δ = 0]. At the preset (n = 2000,
    ℓ = 0.15) neighbouring postcodes have correlation 0.87.
  - Draw by circulant embedding on a torus with its own side per axis, M_e =
    fast_len(max(2(K_e − 1), K_e + P)) with P = ceil((8.0·ℓ)·√n) and K_e
    the bounding-box extent of axis e (108 × 108 at the preset); eigenvalues
    Λ = Re rfft2 of the wrapped covariance table; one
    `standard_normal((M_a, M_b))` from `spatial/field`; Y = irfft2(√Λ ⊙
    rfft2(W)). Restricted to the country, the field has exactly the target
    covariance. Guard: min Λ < ν/4 raises `WorldError`; a slow test over
    every valid n and 49 ranges in [0.02, 0.5] asserts the worst case. The
    field values are stored in the card; `World.from_dict` never redraws.
  - Component `postcode` (`insbench/components/spatial.py`, built only when
    `postcode_weight` > 0): the field residualised on the region on R
    (policy-weighted region means, grouped by the geometry's region of each
    postcode) and standardised on R. On R it is exactly orthogonal to every
    function of the region and a function of the postcode alone (the D-063
    analogue). Guards as for the vehicle model. λ uses the postcode's value
    whatever the policy's `region` column says; `World.lambda_true` does not
    check consistency (spec §11).
- **Alternatives:** dense Cholesky of the n × n covariance (O(n³), dependent
  on BLAS and the thread count); an eigendecomposition (the symmetric grid
  has degenerate eigenvalues, so eigenvectors are not reproducible); random
  Fourier features (not exactly Gaussian, the covariance random per world);
  a lattice SPDE or GMRF field (exact only for a lattice covariance); an
  exponential covariance (rough surfaces); a torus side set from the width
  only (a critic's finding: the two extents differ by one for 174 values of
  n in [200, 5000]); spectral synthesis from the Matérn spectral density
  (positive by construction and would remove the guard; open, spec §11); no
  residualisation on the region (a world-dependent part of the effect would
  go to the region level, which a 20-parameter GLM captures); postcode
  effects inside `lin` (`lin` is the GLM design, D-025).
- **Rationale:** the embedding is exact and cheap (under 3 ms and a few MB at
  the largest torus), and design probes found differences of at most 1e-13
  between FFT implementations, far inside the 1e-10 budget of invariant 1.
  The nugget is the unstructured postcode part and carries positive
  definiteness, since the Matérn part alone is indefinite on the torus at
  long ranges. A scan over n = 200, 250, …, 5000 and 49 ranges gave a
  smallest eigenvalue of 0.076 (n = 4900, ℓ = 0.5), and a probe over every
  n at ℓ = 0.5 about 0.075 (n = 4935), both above ν/4 = 0.025.

## D-097 · 2026-12-15 · Five shares; ceilings unchanged; recovery refused with hc effects

Amends D-057 (both classes stay on the ten base features).

- **Decision:**
  - `reference["shares"]` becomes a partition of Var_R(log λ) with the keys
    `linear`, `nonlinear`, `vehicle_model`, `postcode`, `interaction`, in
    this order: `linear` = R²(η | X_lin); `nonlinear` = R²(η | A) −
    `linear`; `vehicle_model` = R²(η | A ⊕ z_vm) − R²(η | A); `postcode` =
    R²(η | A ⊕ z_vm ⊕ z_pc) − R²(η | A ⊕ z_vm); `interaction` = 1 −
    R²(η | A ⊕ z_vm ⊕ z_pc). A is the additive design of §5.6 on the base
    features of R, z_vm and z_pc the single standardised component columns.
    The R² come from Frisch–Waugh–Lovell steps on the factor of A that §5.6
    caches (no new factorisation, inner products by `np.sum`). An absent
    component contributes exactly 0.0 and is not computed; the shortcut of
    §5.6 (R²(η | A) := 1) applies only when `inter`, `vehicle_model` and
    `postcode` are all absent. At levels 0–2 the three old values are
    bit-identical and the two new keys are 0.0. The severity reference gets
    the same five keys.
  - `Ceilings`, `Task.ceilings` and the classes of §8.7 are unchanged: both
    classes stay on the ten base features, and `vehicle_model` and
    `postcode` never enter a class. At level 3, 1 − additive holds the hc
    effects together with the interactions; the level-2 criterion
    1 − additive ≥ 0.08 is not a level-3 criterion. The overview's additive
    class is amended to "any function of each integer and categorical base
    feature".
  - `coefficient_recovery` refuses (`ValueError`, after the refusal of
    `weights` other than (1, 0, 0), so level 3 gets that message) a task
    whose `vehicle_model_weight` or `postcode_weight` is positive, for `target="frequency"` and
    `target="severity"`: both truths then have terms outside the 39 columns
    of the card's coefficients. With hc columns at weight 0 the frequency
    test runs on the flat GLM, whose indicator columns have true coefficient
    0; columns the engine drops are left out of df. The size of that test is
    not measured (spec §11).
- **Alternatives:** a public field `additive_coarse` (a ceiling with nested
  hc indicators), or separate ceilings for the two hc features (public API
  changes after 0.1, owner questions, spec §11); a coarse class only inside
  the tests and benchmarks (the quantity that defines the level would not
  reach users); one indicator per hc level in the additive class; a dense
  least-squares fit on [A, z_vm, z_pc] for the shares (the same values, a
  new factorisation).
- **Rationale:** an indicator class on a 40 000-policy test part is dominated
  by in-sample averaging of the non-additive truth over cells of about 20
  policies: in design probes on tuning worlds 0 and 1 with no postcode
  effect at all, the KL-optimal postcode factor on the test part gained
  about 0.04 of the Score at 2 500 postcodes, the same with postcodes drawn
  at random, which is about the size of the effect such a ceiling would
  certify. The exact shares on R certify the level without that bias and
  without sample noise (L3.3, D-085). The `vehicle_model` share is about
  w_vm / Var_R(η), because z_vm is orthogonal to the brand and independent
  of the other features given the brand; A holds the density spline, so it
  can take the small chance part of z_pc tied to density through the copula.
  Tests check the shares against an independent dense least-squares fit to
  1e-10.

## D-098 · 2026-12-16 · Level-3 preset after tuning

- **Decision:** the level-3 preset (`geography`) is level 2's knobs plus
  `n_vehicle_models` 400, `vehicle_model_weight` 0.15, `n_postcodes` 2000,
  `spatial_range` 0.15 and `postcode_weight` 0.15, with the three drift
  knobs at 0. These are the provisional values of spec §12.7. They pass
  steps 1 and 2 of the tuning rule at the first attempt; step 3 (runtime)
  failed on world 16, and by lead decision the engine was made faster
  instead of lowering `n_postcodes` (see Step 3), so they are kept. They stay
  provisional in the sense of D-091 (no source).
- **Protocol:** the tuning rule of spec §12.7 on `dgp_seed` 0–99 with `seed`
  0 only (D-023, D-090); no acceptance world was used. Fixed before tuning:
  `n_vehicle_models` 400, `spatial_range` 0.15, `n_postcodes` 2000 and level
  2's other knobs.
- **Step 1, weights from the shares** (w_vm = w_pc = 0.15, 100 worlds,
  shares of Var_R(log λ)):

  | Share | Median | Min | Max |
  | --- | --- | --- | --- |
  | `linear` | 0.5354 | 0.4671 | 0.5700 |
  | `nonlinear` | 0.0463 | 0.0309 | 0.0736 |
  | `vehicle_model` | 0.0905 | 0.0844 | 0.0991 |
  | `postcode` | 0.0875 | 0.0729 | 0.0976 |
  | `interaction` | 0.2377 | 0.2165 | 0.2664 |
  | `vehicle_model` + `postcode` | 0.1778 | 0.1640 | 0.1967 |

  Both conditions hold: the smallest sum, 0.1640, is at least 0.12, and the
  medians of the two shares, 0.0905 and 0.0875, are at least 0.05. The
  weights are not raised. The formula estimate of §12.7 (each about 0.09,
  the sum about 0.17–0.18) is met.
- **Step 2, L3.2 on tuning worlds 0–19** (`seed` 0, 200 000 policies,
  `split("random", 0.2)`):
  - L3.2 gap (`PoissonGLMM()` − `PoissonGLM` without the hc columns):
    positive in 20 of 20 worlds, median 0.0803, min 0.0520, sd 0.0131 (rule:
    positive in every world and min ≥ 0.01; passes);
  - L3.1 gap (`PoissonGLMM()` − flat `PoissonGLM()`): median 0.5406, min
    0.4453, sd 0.0550;
  - `PoissonGLMM()` − `PoissonGLMM(spatial=False)`: positive in 20 of 20,
    median 0.0289, min 0.0139;
  - median Scores: `PoissonGLMM` 0.6669, flat `PoissonGLM` 0.1323,
    `PoissonGLM` without the hc columns 0.5866.
- **Step 3, runtime** (single process, two BLAS threads): `PoissonGLMM` took
  15.1 and 14.9 s on world 16 (26 updates), and 11.1, 10.2, 7.1 and 8.2 s on
  worlds 14, 11, 0 and 5. World 16 exceeded the 15 s of the rule, which says
  to lower `n_postcodes` to 1500 and repeat from step 1. Lead decision:
  speed up the engine's Hessian instead (the block-structured Gram matrix of
  D-099), which changes no data and leaves the fits equal to rounding.
  Measured in interleaved runs at a load average of 4–5, `PoissonGLMM().fit`
  went from 18.45 to 7.70 s on world 16 and from 9.94 to 3.45 s on world 0;
  the runtime test at the level-3 size went from 14.2 to 6.5 s.
- **Alternatives:** lowering `n_postcodes` to 1500 and repeating from step 1,
  as the rule says (it would change the level to pay for the cost of one
  baseline, while the same fits can be made faster without changing any
  result).
- **Rationale:** step 3 protects the runtime target of `PoissonGLMM` (≤ 15 s
  at 160 000 training policies and the level-3 preset, §12.10); the faster
  engine meets it with margin and keeps the preset and every estimate. The
  median L3.2 gap, 0.0803, is above the design's estimate of 0.035–0.05
  (§12.12), and its smallest value is about 4 times the sd over the 20
  worlds; the 20 tuning worlds share one portfolio (`seed` 0, D-058), so
  this sd does not include sample noise. The level-3 golden files were
  written after this tuning (§12.11).

## D-099 · 2026-12-15 · Sparse Poisson engine; flat `PoissonGLM` and `PoissonGAM`

Amends D-045 (on the sparse engine).

- **Decision:**
  - `insbench/baselines/_sparse.py` (internal, numpy and scipy only) fits
    penalised Poisson models with a dense block (first column the
    intercept) and one-hot blocks given by codes, the design held as CSR,
    with optional quadratic penalties per block. Newton with Cholesky after
    unit-diagonal scaling, step halving on the objective change summed term
    by term with `expm1`; it stops when max |δη| < 1e-10 or when the gain of
    the full step is below 1e-12·(|ℓ| + 1), at most 100 iterations
    (otherwise `converged` False and a `RuntimeWarning`); when the Cholesky
    of the Hessian fails it solves on the columns kept by `dpstrf`. The
    `MIN_RATE_RATIO` separation warning and the HC0 covariance (fits without
    penalty) are those of the statsmodels path. Steps 1–5 (checks, D-045,
    rank) run once per problem and can be reused by later fits with other
    penalties and a warm start (the GLMM).
  - D-045 in one pass, on the unpenalised columns: a non-negative column
    that is non-zero on some training policy and zero on every policy with
    claims is dropped (coefficient 0, covariance NaN) and its policies are
    left out of the fit; then columns zero on every kept policy are dropped
    silently. One pass suffices, and the code asserts it. One
    `RuntimeWarning` gives the number of such columns, the first 10 names
    in design order and the number of policies left out. n_fit ≤ k raises
    `ValueError` (before the warning, as on the statsmodels path). Rank by
    `dpstrf` of the unit-diagonal exposure-weighted Gram matrix with
    `RANK_TOLERANCE` 1e-10 (§8.7): dependent columns get coefficient 0 and
    NaN covariance in their rows and columns only.
  - Flat `PoissonGLM` and `PoissonGAM` use the engine iff `X` has a column
    `vehicle_model` or `postcode`, whatever its truth weight; otherwise the
    v0.2 statsmodels path runs unchanged. Design: the v0.2 design, then one
    unpenalised block per hc column, `vehicle_model` first, with one
    indicator per level except one reference per parent (brand, region),
    named `vehicle_model[<label>]` and `postcode[<label>]`. The reference of
    a parent is, among its levels with at least one training claim, the one
    with the most training exposure (`math.fsum`; the smallest code on a
    tie); a parent without training claims takes its level with the most
    training exposure. Parents and the grid come from the catalogue and
    `postcode_table`, never from the labels' text, and the hc columns must
    be categoricals with exactly those labels in order (`TypeError` or
    `ValueError` otherwise; task data always qualify).
  - Hessian assembly (lead decision, 2026-12-16): X' diag(w) X is built
    block by block, with BLAS for the dense block, one sparse-dense product
    (through the CSC transpose of the indicator columns) for the indicator
    × dense blocks and `bincount` for the indicator blocks, in the Newton
    Hessian, the inverse Hessian and the HC0 bread and meat. The rank Gram
    of step 5 still uses `ceilings._gram`, so the rank decisions are
    bitwise unchanged.
- **Alternatives:** statsmodels' dense IRLS on the flat design (a dense
  160 000 × 2 400 design alone takes about 3.1 GB in float64); moving every
  Poisson regression to the engine (level 0–2 results would change in the
  last digits; open, spec §11); iterating the D-045 rule until stable (one
  pass is provably enough: a left-out policy has no claim, so every kept
  column with a claim keeps it); the reference with the most training
  exposure among all levels (a reference without claims leaves its parent's
  effect without a finite estimate); the minimum-norm solution and wholly NaN
  covariance of statsmodels for dependent columns; for the Hessian, keeping
  `ceilings._gram` (about 110 ms per call, 10.5 s of a 15 s `PoissonGLMM`
  fit at level 3), `dsyrk` on √w·F (adds a rounding of √w) or reusing the
  last Newton Hessian for the inverse (it is evaluated one step before the
  estimate); the block Gram also for the rank step (a change at rounding
  level could change which of exactly dependent columns is dropped, and so
  the parameters).
- **Rationale:** the engine makes the flat GLM and the GLMM feasible at about
  2 450 columns (target ≤ 5 s and ≤ 1.5 GB for the flat GLM at 160 000
  training policies; a prototype took 1.4 s at 1 709 columns on a tuning
  world), while levels 0–2 keep their accepted results. Equivalence tests:
  on designs both paths can fit, coefficients and fitted log rates agree
  within 1e-8 and HC0 covariances within 1e-6. The block Gram is about ten
  times faster per call (11.3 ms against 109–112 ms on the level-3 GLMM
  design of tuning world 16) and agrees with the sparse product to rounding:
  every entry within 3.2e-17·√(G_jj G_kk); on tuning worlds 0 and 16 the
  same iteration counts, GLMM fixed parameters within 9.6e-14 relative,
  flat-GLM parameters within 2.0e-11 relative. Whole flat-GLM fits went from
  1.81 to 0.87 s (world 16) and from 1.95 to 1.04 s (world 0).

## D-100 · 2026-12-15 · `PoissonGLMM`

- **Decision:**
  - `PoissonGLMM(*, spatial=True)` is a public baseline in
    `insbench.baselines` with core dependencies only; `spatial` must be a
    `bool`. It is a standalone class, not a subclass of the statsmodels
    regressions.
  - Fixed part: `PoissonGLM`'s v0.2 design (X_lin with the brand and region
    one-hot, then the extra numeric columns), unpenalised, with steps 2–5 of
    the engine. Random effects, one block per hc column, every level of the
    category list (no reference): vehicle models b_m ~ N(0, λ_m⁻¹ I),
    shrinkage around the brand's fixed effect (credibility); postcodes with
    precision λ_s L_G + λ_n I, L_G the Laplacian of the rook graph of the
    grid of `postcode_table(n)`: a proper conditional autoregressive prior
    of Leroux type (τ = λ_s + λ_n, ρ = λ_s/τ), not "ICAR plus iid"; λ_n I
    with `spatial=False`.
  - Penalties by empirical Bayes: the Laplace-approximate marginal
    likelihood maximised by the generalised Fellner–Schall update (Wood and
    Fasiolo 2017), all penalties together from the same inner fit; the
    eigenvalues of L_G by `eigvalsh` once per n (the country is a disc, so
    there is no closed-form spectrum); bounds λ_m, λ_s ∈ [1e-2, 1e8] and
    λ_n ∈ [1, 1e8] when spatial ([1e-2, 1e8] otherwise); start 1/0.3²;
    stop when no penalty changes its logarithm by 0.01 or more, at most
    `MAX_UPDATES` updates, otherwise a `RuntimeWarning`; then a final inner
    fit, warm-started, at the last penalties. No cross-validation, no random
    numbers.
  - `MAX_UPDATES` is 200 (raised from 50 on 2026-12-16, lead decision).
  - Attributes: `columns`, `params`, `random_effects`, `variance_components`,
    `converged`, `n_outer`, `n_iter`; no covariance. A level without
    training policies is predicted at 0 in an iid block (its parent's fixed
    effect) and at the neighbour average λ_s Σ_q b_q / (λ_s deg_p + λ_n) in
    the spatial block. Without hc columns it fits the fixed part alone and
    agrees with `PoissonGLM` within 1e-8. Frequency only.
- **Alternatives:** Bühlmann–Straub moment estimates after a GLM without the
  hc columns (no estimate of the spatial precision); a fixed penalty (puts
  knowledge of the data-generating process into a reference baseline);
  cross-validation or GCV (many fits at about 2 400 columns, and randomness
  or a stream); a BYM model with two effects per postcode, or a tensor
  spline of the coordinates (doubles the postcode columns, or adds knots;
  open, spec §11); no lower bound on λ_n (empirical Bayes drives it towards
  0 on smooth fields and does not converge); `MAX_UPDATES` 50.
- **Rationale:** the penalties are principled (REML-like) and deterministic,
  and one formula covers the iid and the spatial blocks. The λ_n bound caps
  the variance of the smoothest modes at 1, harmless for effects of sd about
  0.2. `MAX_UPDATES`: in the drift confirmation of D-107, the fit on tuning
  world 11 at level 3 (out-of-time split, setting F) stopped at 50 updates
  with the penalties still changing by a factor of 1.02; with 200 it
  converges at update 57, and the two Scores are 0.63060 and 0.63073.
  Typical level-3 fits need fewer updates (11 and 26 on tuning worlds 0 and
  16) and are unchanged. With the block Gram of D-099 a level-3 fit takes
  about 3–8 s, against the target of 15 s.
- **Known limitations:** Fellner–Schall converges slowly when a block has
  (near-)zero variance, which is inherent to the update: with a redundant hc
  column (weight 0) or no effect in a block, a fit can stop at the update
  limit with a warning and `converged` False, while its predictions are
  practically unaffected (implementation probes at 5 000 and 60 000
  policies, with the earlier limit of 50). The Leroux pair converges slowly
  when the spatial signal is weak relative to the claims, so learning-curve
  fits at small n are expected to warn, and the benchmarks count them
  separately. The runtime target names `spatial=True` at the level-3 preset;
  `spatial=False` took 42 updates and 24.6 s on a smooth toy field at
  160 000 policies, before the block Gram.

## D-101 · 2026-12-15 · hc features as integer codes in LightGBM

- **Decision:** in `LightGBMPoisson` and `LightGBMTweedie` the schema hc
  features `vehicle_model` and `postcode`, and only these, enter as integer
  codes, as numeric features: for a `Categorical` column the position in its
  category list (brand-major and region-major, so contiguous code ranges are
  brands and regions), for a string or object column the position in the
  sorted distinct training labels (the encoder's v0.2 rule); a missing or
  unknown value is NaN. Every other categorical, a user's large one
  included, stays a native LightGBM categorical, so levels 0–2 are
  unchanged. The hyperparameters stay those of D-044. A numeric column
  named `vehicle_model` or `postcode` stays numeric.
- **Alternatives:** native categoricals with the D-044 parameters (overfit
  badly at these cardinalities); stronger categorical regularisation for
  every categorical (changes D-044 and the level 0–2 results); integer codes
  for every categorical above a size threshold (would also change a user's
  large categorical).
- **Rationale:** the LightGBM documentation (Advanced Topics, categorical
  features) advises that for high-cardinality categoricals "it often works
  best to treat the feature as numeric". Restricting the rule to the two
  schema features keeps every other result unchanged. The code order is
  arbitrary in principle, so LightGBM's Score at level 3 is a result about
  this encoding, not about the model class (spec §11).

## D-102 · 2026-12-15 · Calendar and start dates

- **Decision:**
  - Constants of `insbench/timeline.py`, fixed (not knobs, not calibration
    claims): `ORIGIN` 2021-01-01 (day 0, price level 1), `N_START_DAYS`
    K = 1 826 (start days 2021-01-01 … 2025-12-31), `YEAR_DAYS` 365 and
    `HORIZON` T = (K − 1 + 365)/365 = 6.0.
  - Start day k_i = min(K − 1, ⌊K·u_i⌋), with u_i one `random(n)` draw from
    `timeline/start`, made for every task at every knob value;
    `start_date` = `ORIGIN` + k_i days. The period at risk is the days
    k_i … k_i + D_i − 1, with D_i the day count of §4.5 (draws unchanged,
    e_i = D_i/365); its last day is at the latest 2026-12-30, derivable and
    not stored. A year is 365 days; leap days are calendar labels only (a
    365-day policy that starts on 2024-01-01 ends on 2024-12-30). Start days
    are independent of exposure, and at ξ = 0 of everything else.
  - `Task` stores the start days and the claim day offsets as int64 and
    builds the datasets' dates from them; `make_task` takes D_i as
    `timeline.days_at_risk(exposure)` = max(1, ⌊365·e_i + ½⌋), exact for
    task data. Golden snapshots store dates as int64 day offsets from
    `ORIGIN`.
  - `Dataset.start_date` accepts any `datetime64` unit whose values are whole
    days (converted exactly with integer arithmetic, coarse units and unit
    multiples included), no NaT, and stores `datetime64[D]` read-only;
    frames use `datetime64[s]` (pandas holds no `[D]` unit), CSV writes ISO
    dates `YYYY-MM-DD`. The task identity check (D-037) also compares start
    dates when the dataset has them, and the claims check requires
    0 ≤ claim_date − start_date ≤ D_i − 1 when both are present.
- **Alternatives:** calendar-exact years (open, spec §11); passing the
  integer day count of `portfolio._exposure_days` to `make_task`, as spec
  §12.8 describes (the same integers for task data, where the tests check
  D_i/365 = exposure exactly); numpy's unit casts for the date conversion
  (they wrap silently for large `Y` or `M` values and raise for
  attoseconds).
- **Rationale:** an IEEE product and floor make the start days identical on
  every platform; 365-day years match exposure (D-021); a fixed five-year
  window puts the out-of-time test part (`test_size` 0.2) about 2.5 years
  after the training mean (D-106).

## D-103 · 2026-12-15 · Covariate drift

- **Decision:** `covariate_drift` ξ is a portfolio knob: the world, R and β₀
  do not depend on it (D-056), and the truth is the same function of x. The
  drift is a deterministic transport of the existing draws of §4 by the
  policy's own start time τ_i, with rates per year (prov.), identical in
  every world (D-020):
  - `driver_age`: A = min(90, 18 + ⌊73·B^exp(−0.03 ξ τ_i)⌋), B the Beta draw
    (the portfolio ages);
  - `vehicle_age`: V = min(30, ⌊G·exp(0.04 ξ τ_i)⌋), G the Gamma draw;
  - `density`: log density = m_r + 1.1 Z + 0.04 ξ τ_i, then the clip of §4;
  - `fuel`: logits relative to petrol, diesel 0.1 + 0.04 (V − 7) − 0.30 ξ τ_i
    and hybrid −2.0 − 0.30 (V − 3) + 0.50 ξ τ_i e^(−V/5), one CDF row per
    policy with the uniform and the comparison rule of §4.

  Every formula is evaluated left to right as written. No stream gains or
  loses a draw, and at ξ = 0 the v0.2 code path runs (no transport by a
  factor 1). Every ghost draw of §4 gets the same transport with the
  policy's own τ_i; the ghost region of `density` and the ghost latent Z'
  of the postcode are not transported. `licence_years`, `bonus_malus`,
  `vehicle_power`, `vehicle_brand`, `vehicle_model` and the noise features
  follow through the DAG; `region`, exposure and the postcode do not drift.
  `feature_dag` stores each rule and its rates at every knob value.
- **Alternatives:** a ghost-like mixture with a "future" distribution (new
  streams per feature, draws not paired across ξ, mixture shapes); exact
  Beta and Gamma parameter paths (per-policy inverse incomplete Beta and
  Gamma functions: slower and platform-sensitive, for no gain over a
  monotone transport); ghosts without the transport (a critic's finding:
  the marginals would then depend on d under drift).
- **Rationale:** no new stream, bit-identical at ξ = 0, paired across ξ for
  the start dates, `driver_age`, `licence_years`, `vehicle_age`, `fuel`,
  `region`, `density`, `area`, the postcode and exposure (as for d in
  D-055, `bonus_malus`, `vehicle_power`, `vehicle_brand` and
  `vehicle_model` are not paired), and exact population values at every τ,
  which the tests recompute. With the transported ghosts the marginal of
  every DAG feature is the same at every d, at every τ and unconditionally.
  The postcode is drawn from the latent Z and the region (D-095), which the
  transport does not change, so Pr(postcode | region, τ) is exact at every
  start time and the log density within every postcode shifts by
  0.04 ξ τ_i. ξ = 1 is a stress setting, not a realistic trend (spec §11):
  at τ = 5 the mean driver age is 49.04 against 45.58 at τ = 0, and the
  hybrid share among vehicles of age ≤ 2 is 57.9 % against 11.3 %. The
  density median at τ = 5 is 261.71·e^0.2 = 319.654; the first table of the
  spec printed 319.6, now 319.7.

## D-104 · 2026-12-15 · Concept drift

- **Decision:**
  - For `concept_drift` ζ > 0 the world also holds a drift world on the same
    R: `lin`, `nonlin` and `inter` rebuilt by the builders of §5.2–5.4 with
    the component target `"drift"`, stream roots `drift_lin`, `drift_nonlin`
    and `drift_inter` (the mechanism of the `sev_*` roots, D-075), the
    level's weights, step share and interaction settings, and the
    frequency's signs, anchors, shapes, saturation, young-driver prior and
    residualisation. The drift `inter` reuses the base world's selected
    terms (their whitelist positions, in selection order) and draws only new
    term weights, level scores and signs from `drift_inter/term_<kk>`. The
    components `vehicle_model` and `postcode` are shared by both ends (no
    drift streams). At ζ = 0 nothing of it is built.
  - With η̃_0 the base world's normalised predictor and η̃_1 the drift
    world's, m = (1 − ζ) η̃_0 + ζ η̃_1 and η̃_end = m / sd_R(m); β₁ is the
    closed-form intercept of η̃_end. log λ(x, τ) = a + b·τ on [0, T] with
    a = β₀ + c₀ and b = κζ + ((β₁ − β₀) + (c₁ − c₀))/T, c₀ and c₁ the
    clipped scaled predictors of the two ends. `World.lambda_true(X)` stays
    the instantaneous rate at τ = 0; the truth of a policy is its period
    average exp(a + b τ_i)·φ(b e_i) (D-086), computed through its logarithm
    and floored as in §5.5, with no second clip.
  - κ is the level trend per year at ζ = 1: a module constant
    (`timeline.LEVEL_TREND`), not a knob, the same in every world, and
    stored in the card; `World.from_dict` evaluates with the stored value,
    so a card reproduces its world after κ is retuned. Its tuned value,
    −0.12, is in D-107 (with the candidate list continued by D-125).
  - `coefficient_recovery(target="frequency")` refuses `concept_drift` > 0
    (`ValueError`): the period-average truth is not log-linear in X_lin.
- **Alternatives:** a level trend only (relativities never drift, and a date
  main effect fixes it); positive per-feature multipliers of the main
  effects (change the level's difficulty along the path at random);
  time-varying component weights (do nothing at level 0 and add
  interactions at level 1); a constant-sd rotation between the two worlds
  (not linear in time, so the truth and the claim times would need
  quadrature); a rate fixed at the start date (a calendar trend acting half
  a period late); a drift `inter` with its own term selection (a critic's
  finding: the set of features with an exact main effect would change with
  τ).
- **Rationale:** the linear-in-time log rate gives closed forms for
  `lambda_true`, the claim-time sampler and `mu_true` (D-105). Where no clip
  is active the part of log λ(x, τ) that depends on x is a combination of
  η̃_0 and η̃_1 with non-negative factors, so the monotone directions of
  §5.3 hold exactly at every τ, and both ends have the level's structure
  (log-linear, additive, pairwise). The unimodality of the driver-age valley
  is not guaranteed by construction; a slow test on the 100 tuning worlds
  reports it. At τ = 0 and τ = T the sd of log λ on R is s, and the
  exposure-weighted R-mean of λ is `target_freq` and `target_freq`·e^(κζT);
  between the ends the sd dips to s·√((1 + c_end)/2) at T/2 (spec §11).
  A vehicle and a place do not change their risk over the window, hence the
  shared hc components.

## D-105 · 2026-12-15 · Claim times, claim dates and inflation

- **Decision:**
  - Given x_i and Θ_i, claims arrive at an intensity ∝ e^(b_i τ) on the
    period, so given N_i the claim times are i.i.d. with that density,
    independent of Θ_i and of the amounts. One `random(M)` draw from
    `claim_times` in claim order, for every task (also at ζ = r = 0); with
    z_i = b_i e_i, q = v if |z_i| < 2⁻¹⁰²² and otherwise q =
    log1p(v·expm1(z_i))/z_i (the inverse CDF of a density ∝ e^(z q) on
    [0, 1)). Day offset o = min(D_i − 1, ⌊D_i q⌋), `claim_date` =
    `start_date` + o days; claim time t = (k_i + D_i q)/365 years, used by
    inflation only and not stored. At ζ = 0 the offset is an IEEE product
    and floor.
  - Inflation `inflation` r: price index I(t) = (1 + r)^t = e^(ι t), ι =
    log1p(r), price level 1 at `ORIGIN`, so `target_sev` is in money of
    2021-01-01 and R, γ₀ and the severity reference statistics describe
    τ = 0. When r > 0 each amount of §10.4 is multiplied by exp(ι t) of its
    claim time, and `mu_true` = μ⁰(1 + ρφ)·F_i with F_i = exp(ι τ_i)·φ((b_i
    + ι) e_i) / φ(b_i e_i), the mean of the price index over the claim-time
    density (1 ≤ F_i ≤ 64); `pp_true` = `lambda_true`·`mu_true`. At r = 0
    the amounts and `mu_true` are bit-identical to v0.2.
  - `coefficient_recovery(target="severity")` refuses `inflation` > 0
    (`mu_true` carries the date-dependent factor F_i); it accepts covariate
    drift for both targets, and for the severity `concept_drift` > 0 at
    `inflation` 0, where the estimating equations of `GammaGLM` stay
    unbiased at the true coefficients.
  - There is no severity concept drift in v0.3 (owner): the severity drifts
    through the covariate mix and inflation only.
- **Alternatives:** claim times uniform on the period (right only for a
  constant rate); inflation on the discrete claim day (the amount would be
  an exact function of the published date, but the closed forms are
  messier).
- **Rationale:** the sampler follows the drifting rate exactly, and the
  closed forms keep E[ΣS | x, start, exposure] = e·`lambda_true`·`mu_true`,
  so Excess stays exact for every target, tail, ρ, ξ, ζ and r, under both
  splits (spec §12.8). The published `claim_date` is the day of t while the
  amount uses t itself; the difference is below ι/365 in log (spec §11).

## D-106 · 2026-12-15 · The out-of-time split

- **Decision:** `Task.split("out_of_time", test_size)`; `SPLIT_KINDS`
  becomes `("random", "out_of_time")`. `test_size` is validated as in §3.1
  and n_test = ⌊test_size·n + ½⌋, both parts non-empty. The policies are
  ordered by start day descending, then `policy_id` ascending; the test
  part is the first n_test, the training part the rest, both sorted by
  `policy_id` with their claims and start dates. Every training policy
  starts on or before every test policy; a training period may run into the
  test window, and exposure is never cut. No stream is used: the split
  depends only on `seed` (through the start days), n and `test_size`, is
  deterministic, and the test part of a larger `test_size` contains that of
  a smaller one. It is always available.
- **Alternatives:** a split by calendar exposure, cutting periods at a date
  (changes exposure values and breaks the dataset identity of D-037 and the
  per-policy truth; not offered, spec §11); the split only under drift (no
  placebo at the defaults).
- **Rationale:** a split by underwriting cohort keeps every policy period
  whole, so exposure, the truth and the claims of a policy are those of the
  task in both parts. Without drift the start days are independent of the
  features, exposure, truth and claims, so the pair (train, test) has the
  distribution of a random split of the same sizes: a placebo whose Score
  differs from the random split's only by sampling noise. With `test_size`
  0.2 the test part is about the policies starting in 2025, about 2.5 years
  after the training mean. The overview sentence "the split is
  deterministic through the stream `split`" holds for `"random"` only (spec
  §11).

## D-107 · 2026-12-16 · Drift acceptance: one setting per target, tuning and result

The candidate list of κ was continued by D-125 after it was exhausted.

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): the
reading of D-090 used here (the noise sd from `dgp_seed` 0 with `seed`
1–20) is confirmed. κ = −0.12, which reaches the default path of level 4
through `concept_drift` 0.25 (D-139), is frozen for major 1; r_S = 0.10 and
r_P = 0.15 stay the settings of the drift criterion (invariant 9). All
three have no source: "frozen, no source" in `docs/calibration.md`.

- **Decision:**
  - Criterion (the roadmap's): with drift switched on, every baseline scores
    lower out of time, Score(`out_of_time`) < Score(`random`), for every
    model, level and world, with no exception. Models: frequency `Null()`,
    `PoissonGLM`, `PoissonGAM`, `LightGBMPoisson`, and `PoissonGLMM()` at
    level 3; severity `Null(target="severity")` and `GammaGLM`; pure premium
    `Null(target="pure_premium")` and `LightGBMTweedie`. Scope: levels 0–3
    at their presets plus the drift setting of the model's target, worlds
    2000–2019, 200 000 policies, `test_size` 0.2; each model fitted on the
    training part of each split. Check: `Oracle` scores 1 on both splits.
  - One drift setting per target, applied as overrides to the level preset:
    F (frequency) `covariate_drift` 1, `concept_drift` 1, `inflation` 0,
    with the level trend κ; S (severity) `covariate_drift` 1,
    `concept_drift` 0, `inflation` r_S; P (pure premium) `covariate_drift` 1
    and `inflation` r_P, with `concept_drift` 0, or 1 only if the tuned κ is
    positive.
  - Tuning rule (spec §12.12), fixed before any acceptance run, on
    `dgp_seed` 0–99 with `seed` 0: candidates in a fixed order (κ ∈ −0.04,
    −0.06, −0.08, −0.10, +0.04, +0.06, +0.08, +0.10; r_S ∈ 0.05, 0.10, 0.15,
    0.20; r_P ∈ 0.10, 0.15, 0.20, 0.30); a screen of each candidate on all
    100 worlds and 4 levels by two deterministic proxies, the margin ΔS =
    Score(random) − Score(out of time) of the target's `Null` and of the
    frozen-time oracle (the truth of each test policy with its start time
    replaced by the training mean τ̄), both ≥ 0.02 (prov.) in every world
    and at every level; then confirmation of the first candidate that passes
    by fits on worlds 0–19, which needs ΔS ≥ 4·sd_{m,L} (prov.) for every
    model in every world, with sd_{m,L} the sd of the paired difference of
    model m at level L measured on `dgp_seed` 0 with `seed` 1–20 (D-090);
    if it is not confirmed, the next candidate is screened. No κ of the list
    was confirmed; D-125 continued the negative candidates in steps of 0.02
    (−0.12, −0.14, …, −0.20).
  - Chosen: κ = −0.12 (`insbench.timeline.LEVEL_TREND`, commit 69250f5),
    r_S = 0.10 and r_P = 0.15 (`benchmarks/drift_table.py`); P uses
    `concept_drift` 0 because κ < 0. r_S and r_P are the first candidates of
    their lists that pass the screen, and both are confirmed. Of the eight
    listed κ, −0.04, +0.04 and +0.06 fail the screen and −0.06, −0.08,
    −0.10, +0.08 and +0.10 pass it but are not confirmed; −0.12, the first
    candidate of the continuation (D-125), passes the screen and is
    confirmed, with a smallest margin of 4.7 noise sds. All three stay
    provisional in the sense of D-091 (no source).
  - Implementation (lead decision, 2026-12-16): the drift criterion lives in
    `tests/test_acceptance_drift.py`, marked `slow`, `drift` and
    `v03_acceptance`, and runs only with `--runslow --runv03 --rundrift`.
    Every v0.3 acceptance test (level 3, frequency, unchanged data, drift)
    is marked `v03_acceptance` and needs `--runv03` as well as `--runslow`,
    so a routine `pytest --runslow` never scores the worlds 2000–2019.
    `nightly.yml` has a job `drift` (`pytest --runslow --rundrift -m drift`)
    with a timeout of 240 min; both nightly jobs pass `--runv03` since the
    settings are fixed and recorded (D-098, D-107, D-125). The test reads the settings and the model lists from
    `benchmarks/drift_table.py` (loaded by path, its thread settings
    undone), so the tuned values have one source; a fast test checks their
    structure against §12.12. Warnings are recorded: the D-045 warnings of
    `PoissonGLM` and `PoissonGAM` with hc columns are expected, any other
    warning or exception fails a separate test, and a failed fit gives a NaN
    Score, which fails the criterion.
  - `benchmarks/drift_table.py` sets a candidate κ by patching the name that
    `insbench.world` reads as well as `insbench.timeline.LEVEL_TREND` around
    each `make_task`, checks that the world holds the requested κ, and
    restores both; it refuses P with `concept_drift` > 0 when κ ≤ 0. The
    frozen-time oracle uses τ̄, the unweighted mean of k_i/365 over the
    training part of each split.
- **Screen** (step 2): the smallest proxy over the 100 worlds per level,
  (i) `Null` / (ii) frozen-time oracle, in the order tried (κ = −0.12 from
  the continuation of D-125).

  | Candidate | Level 0 | Level 1 | Level 2 | Level 3 | Screen |
  | --- | --- | --- | --- | --- | --- |
  | F, κ = −0.04 | 0.0267 / 0.0205 | 0.0407 / 0.0186 | 0.0314 / 0.0202 | 0.0368 / 0.0211 | fails |
  | F, κ = −0.06 | 0.0718 / 0.0376 | 0.0775 / 0.0351 | 0.0596 / 0.0355 | 0.0708 / 0.0388 | passes |
  | F, κ = −0.08 | 0.1368 / 0.0659 | 0.1153 / 0.0595 | 0.1246 / 0.0593 | 0.1369 / 0.0661 | passes |
  | F, κ = −0.10 | 0.1893 / 0.1064 | 0.1906 / 0.0935 | 0.1925 / 0.0924 | 0.2130 / 0.1039 | passes |
  | F, κ = +0.04 | −0.0005 / 0.0173 | 0.0001 / 0.0167 | −0.0000 / 0.0282 | 0.0007 / 0.0267 | fails |
  | F, κ = +0.06 | 0.0041 / 0.0354 | 0.0058 / 0.0320 | 0.0068 / 0.0473 | 0.0112 / 0.0450 | fails |
  | F, κ = +0.08 | 0.0204 / 0.0598 | 0.0230 / 0.0534 | 0.0276 / 0.0715 | 0.0346 / 0.0704 | passes |
  | F, κ = +0.10 | 0.0492 / 0.0890 | 0.0530 / 0.0808 | 0.0523 / 0.0992 | 0.0663 / 0.1027 | passes |
  | F, κ = −0.12 (D-125) | 0.3075 / 0.1601 | 0.2712 / 0.1377 | 0.2787 / 0.1355 | 0.2997 / 0.1532 | passes |
  | S, r_S = 0.05 | 0.0228 / 0.0878 | 0.0049 / 0.0543 | 0.0118 / 0.0654 | 0.0272 / 0.0741 | fails |
  | S, r_S = 0.10 | 0.2503 / 0.3645 | 0.1209 / 0.2208 | 0.1652 / 0.2717 | 0.2373 / 0.3099 | passes |
  | P, r_P = 0.10 | 0.0078 / 0.0409 | 0.0046 / 0.0307 | 0.0106 / 0.0347 | 0.0101 / 0.0413 | fails |
  | P, r_P = 0.15 | 0.0446 / 0.0887 | 0.0297 / 0.0661 | 0.0515 / 0.0752 | 0.0517 / 0.0895 | passes |

- **First confirmation fits** (step 3 at κ = −0.06, r_S = 0.10 and
  r_P = 0.15; worlds 0–19, `seed` 0, 200 000 policies, `test_size` 0.2,
  both splits, the models of `benchmarks/drift_table.py`): the margin ΔS,
  smallest (world) and median over the 20 worlds. κ does not enter S and P
  (`concept_drift` 0), so their rows are those of the chosen settings.

  | Setting | Model | Level 0 | Level 1 | Level 2 | Level 3 |
  | --- | --- | --- | --- | --- | --- |
  | F | `Null` | 0.0957 (5); 0.1367 | 0.0927 (16); 0.1175 | 0.1001 (9); 0.1241 | 0.0889 (16); 0.1331 |
  | F | `PoissonGLM` | 0.0293 (18); 0.0583 | 0.0372 (17); 0.0872 | 0.0661 (5); 0.0929 | 0.0628 (5); 0.1922 |
  | F | `PoissonGAM` | 0.0324 (18); 0.0602 | 0.0265 (15); 0.0495 | 0.0559 (15); 0.0868 | 0.0523 (5); 0.1860 |
  | F | `LightGBMPoisson` | 0.0336 (9); 0.0622 | 0.0274 (9); 0.0556 | 0.0581 (7); 0.0954 | 0.0581 (5); 0.1011 |
  | F | `PoissonGLMM` | — | — | — | 0.0449 (5); 0.0875 |
  | S | `Null` | 0.2503 (0); 0.4013 | 0.1486 (3); 0.2228 | 0.2191 (7); 0.3237 | 0.2817 (7); 0.3599 |
  | S | `GammaGLM` | 0.3518 (0); 0.4371 | 0.2675 (10); 0.3193 | 0.3263 (16); 0.4061 | 0.3553 (7); 0.4413 |
  | P | `Null` | 0.0506 (9); 0.0804 | 0.0297 (3); 0.0543 | 0.0578 (8); 0.0748 | 0.0698 (5); 0.0943 |
  | P | `LightGBMTweedie` | 0.2358 (0); 0.2793 | 0.2068 (3); 0.2567 | 0.3030 (12); 0.3509 | 0.3307 (5); 0.4154 |

  Every fitted model and `Null` scores lower out of time in every world and
  at every level; the smallest margin is 0.0265 (`PoissonGAM`, level 1,
  world 15). `Oracle` scores 1 on both splits in all 240 rows. Warnings: the
  D-045 warnings of the flat `PoissonGLM` and `PoissonGAM` at level 3 only
  (expected), and one `PoissonGLMM` non-convergence (world 11, level 3, out
  of time) at the former limit of 50 updates, which led to `MAX_UPDATES`
  200 (D-100, D-118).
- **Confirmation** (step 3) of every candidate that passes the screen, in
  the order tried, with sd_{m,L} from `dgp_seed` 0 and `seed` 1–20: per
  level the smallest ratio ΔS/sd_{m,L} over the models and worlds (model,
  world), then the number of (model, world) pairs below 4 sd.

  | Candidate | Level 0 | Level 1 | Level 2 | Level 3 | Result |
  | --- | --- | --- | --- | --- | --- |
  | F, κ = −0.06 | 1.6 (`PoissonGLM`, 18); 40 | 2.4 (`LightGBMPoisson`, 9); 11 | 3.3 (`LightGBMPoisson`, 7); 4 | 1.6 (`PoissonGAM`, 5); 8 | not confirmed |
  | F, κ = −0.08 | 3.0 (`PoissonGAM`, 5); 15 | 5.6 (`PoissonGAM`, 1); 0 | 3.8 (`LightGBMPoisson`, 5); 2 | 3.4 (`PoissonGLMM`, 5); 3 | not confirmed |
  | F, κ = −0.10 | 3.2 (`PoissonGLM`, 9); 4 | 4.9 (`LightGBMPoisson`, 16); 0 | 6.4 (`LightGBMPoisson`, 16); 0 | 4.1 (`PoissonGLM`, 5); 0 | not confirmed |
  | F, κ = +0.08 | 3.4 (`Null`, 14); 1 | 3.5 (`PoissonGLM`, 8); 2 | 4.3 (`PoissonGLM`, 5); 0 | 1.0 (`PoissonGLM`, 2); 22 | not confirmed |
  | F, κ = +0.10 | 6.0 (`PoissonGLM`, 14); 0 | 3.8 (`PoissonGLM`, 8); 1 | 6.5 (`PoissonGAM`, 5); 0 | 1.9 (`PoissonGAM`, 5); 7 | not confirmed |
  | F, κ = −0.12 (D-125) | 4.7 (`PoissonGLM`, 5); 0 | 5.7 (`PoissonGAM`, 14); 0 | 5.2 (`LightGBMPoisson`, 5); 0 | 4.7 (`PoissonGAM`, 2); 0 | confirmed |
  | S, r_S = 0.10 | 7.8 (`Null`, 0); 0 | 5.0 (`Null`, 3); 0 | 6.0 (`GammaGLM`, 16); 0 | 6.9 (`Null`, 7); 0 | confirmed |
  | P, r_P = 0.15 | 7.1 (`Null`, 9); 0 | 4.2 (`Null`, 3); 0 | 6.3 (`Null`, 8); 0 | 5.5 (`Null`, 5); 0 | confirmed |

  The smallest ratios with their margin and sd, and the worlds below 4 sd:
  - κ = −0.06: level 0 0.0293 / 0.0178 (below 4 sd: `LightGBMPoisson` 1,
    2, 3, 5, 6, 7, 8, 9, 11, 15, 16, 17, 18; `PoissonGAM` 1, 2, 3, 5, 6, 7,
    8, 9, 10, 11, 15, 16, 17, 18; `PoissonGLM` 1, 2, 3, 5, 6, 7, 8, 9, 11,
    15, 16, 17, 18); level 1 0.0274 / 0.0114 (`LightGBMPoisson` 9, 10, 15,
    18; `PoissonGAM` 1, 9, 10, 15; `PoissonGLM` 8, 11, 17); level 2
    0.0581 / 0.0174 (`LightGBMPoisson` 7, 15, 17; `PoissonGAM` 15); level 3
    0.0523 / 0.0330 (`LightGBMPoisson` 5; `PoissonGAM` 2, 4, 5;
    `PoissonGLM` 2, 4, 5; `PoissonGLMM` 5).
  - κ = −0.08: level 0 0.0549 / 0.0184 (`LightGBMPoisson` 5, 9, 11, 15,
    18; `PoissonGAM` 5, 9, 11, 15, 18; `PoissonGLM` 5, 9, 15, 16, 18);
    level 1 0.0609 / 0.0109; level 2 0.0856 / 0.0224 (`LightGBMPoisson` 5;
    `PoissonGAM` 5); level 3 0.0621 / 0.0183 (`LightGBMPoisson` 5;
    `PoissonGAM` 5; `PoissonGLMM` 5).
  - κ = −0.10: level 0 0.0819 / 0.0255 (`LightGBMPoisson` 9; `PoissonGAM`
    9; `PoissonGLM` 5, 9); level 1 0.0932 / 0.0192; level 2 0.1355 /
    0.0213; level 3 0.2399 / 0.0580.
  - κ = +0.08: level 0 0.0204 / 0.0060 (`Null` 14); level 1 0.0417 /
    0.0120 (`PoissonGLM` 6, 8); level 2 0.0427 / 0.0099; level 3 0.0286 /
    0.0287 (`PoissonGAM` 1, 2, 3, 4, 5, 6, 8, 12, 13, 17, 18; `PoissonGLM`
    1, 2, 3, 4, 5, 6, 8, 12, 13, 17; `PoissonGLMM` 5).
  - κ = +0.10: level 0 0.0906 / 0.0151; level 1 0.0595 / 0.0157
    (`PoissonGLM` 8); level 2 0.0980 / 0.0150; level 3 0.0595 / 0.0311
    (`PoissonGAM` 2, 5, 6, 17; `PoissonGLM` 2, 5, 6).
- **Noise estimate and smallest margins of the chosen settings** (step 3;
  `dgp_seed` 0, `seed` 1–20 for the sds): per model and level, the smallest
  ΔS over worlds 0–19 (world), sd_{m,L} and their ratio.

  | Setting | Model | Level 0 | Level 1 | Level 2 | Level 3 |
  | --- | --- | --- | --- | --- | --- |
  | F | `Null` | 0.3484 (5); 0.0346; 10.1 | 0.2819 (3); 0.0301; 9.4 | 0.3494 (19); 0.0438; 8.0 | 0.3672 (4); 0.0210; 17.5 |
  | F | `PoissonGLM` | 0.1659 (5); 0.0351; 4.7 | 0.1791 (5); 0.0261; 6.9 | 0.2134 (5); 0.0310; 6.9 | 0.3385 (2); 0.0719; 4.7 |
  | F | `PoissonGAM` | 0.1681 (5); 0.0352; 4.8 | 0.1312 (14); 0.0231; 5.7 | 0.2014 (18); 0.0318; 6.3 | 0.3337 (2); 0.0712; 4.7 |
  | F | `LightGBMPoisson` | 0.1756 (18); 0.0349; 5.0 | 0.1433 (14); 0.0218; 6.6 | 0.1862 (5); 0.0359; 5.2 | 0.2182 (5); 0.0257; 8.5 |
  | F | `PoissonGLMM` | — | — | — | 0.2119 (15); 0.0230; 9.2 |
  | S | `Null` | 0.2503 (0); 0.0320; 7.8 | 0.1486 (3); 0.0298; 5.0 | 0.2191 (7); 0.0293; 7.5 | 0.2817 (7); 0.0407; 6.9 |
  | S | `GammaGLM` | 0.3518 (0); 0.0449; 7.8 | 0.2675 (10); 0.0429; 6.2 | 0.3263 (16); 0.0542; 6.0 | 0.3553 (7); 0.0432; 8.2 |
  | P | `Null` | 0.0506 (9); 0.0071; 7.1 | 0.0297 (3); 0.0071; 4.2 | 0.0578 (8); 0.0091; 6.3 | 0.0698 (5); 0.0128; 5.5 |
  | P | `LightGBMTweedie` | 0.2358 (0); 0.0211; 11.2 | 0.2068 (3); 0.0220; 9.4 | 0.3030 (12); 0.0345; 8.8 | 0.3307 (5); 0.0381; 8.7 |

  Every model of each chosen setting scores lower out of time in every
  world and at every level, and `Oracle` scores 1 on both splits in every
  row. Warnings in the runs of the chosen settings: only the D-045 warnings
  of the flat `PoissonGLM` and `PoissonGAM` at level 3 (expected); no
  `PoissonGLMM` warning at κ = −0.12 (`MAX_UPDATES` 200).

- **Alternatives:** one drift setting for every target (a critic's blocker:
  with κ < 0 the falling frequency and the inflation cancel for the `Null`
  of the pure premium); positive κ first (the level trend would cancel the
  frequency trend that the drifting portfolio already has instead of adding
  to it); the noise sd from worlds that share `seed` 0 (they share their
  portfolio, D-058, and cannot measure sample noise); 5 sample seeds for it
  (with 20 seeds, 19 degrees of freedom, the true sd lies within 0.79–1.37
  times the estimate at 90 %, with 5 seeds within 0.65–2.37, too loose for
  a rule over about 660 comparisons per acceptance run); the drift criterion
  in `tests/test_acceptance.py` under `--runslow` (the nightly slow job
  would grow from about 6 min to about 1 h and peak near 5 GB); the
  criterion only in `benchmarks/drift_table.py` (no CI check).
- **Rationale:** each setting gives its target a trend that a time-unaware
  model cannot follow, without one trend cancelling another. The screen is
  deterministic and cheap (`Null` and an oracle, no fit); the confirmation
  measures what the criterion needs, per model and level. The frozen-time
  oracle's margin is what a perfect time-unaware model loses, and no
  baseline of §12.10 uses the date. The separate job keeps the slow job's
  runtime and memory: the drift criterion took about 80 s per world over the
  four levels on an idle laptop (about 27 min for 20 worlds), up to about
  1 h under load, with a peak RSS of 4.9 GB at level 2.

## D-108 · 2026-12-15 · hc components of the severity truth

- **Decision:** the severity truth gets the two hc components, built like the
  frequency's with independent draws (the D-065 principle):
  z^sev_vm from `sev_highcard/vehicle_model/b<bb>` and z^sev_pc from an
  independent field `sev_spatial/field` with the same family, range, nugget
  and torus, each with the same centring or residualisation and
  standardisation over the policies of R, and η^sev = Σ √w_k z^sev_k with
  the same weights `vehicle_model_weight` and `postcode_weight` and the same
  combine order. γ₀ and `mu_true` keep the formulas of §10.3; the hc
  components have no direction. Card blocks as for the frequency, with
  `"target": "severity"`; the severity reference gets the five shares. The
  hc components do not drift (there is no severity concept drift in v0.3).
  `coefficient_recovery(target="severity")` refuses positive hc weights
  (D-097); `GammaGLM` ignores the hc columns (D-089), so it misses these
  effects.
- **Alternatives:** hc effects for the frequency only (severity unchanged at
  every level, but it ignores the main use of the vehicle model in
  practice, repair cost); a severity effect correlated with the frequency
  effect (for example sports cars; no source for the correlation); a
  penalised gamma GLMM as a severity baseline (more scope in a full stage;
  open, spec §11).
- **Rationale:** one construction for both truths keeps the levels
  comparable, and independent streams keep the two truths different while
  each stays reproducible (D-065). Because the hc draws of frequency and
  severity are independent, the hc effects add no correlation between
  log λ and log μ, so `corr_log_lambda_log_mu` at level 3 falls below its
  level-2 value. That no severity baseline models them, and whether v0.4
  adds one, is open (spec §11).

## D-109 · 2026-12-16 · Knobs, feature sampling and the reference sample in code

- **Decision:**
  - The eight knobs of spec §12.1 are required fields of `Knobs`, like every
    other field (no dataclass defaults); the presets of levels 0–2 spread
    one table of their "off" values (`config._V03_DEFAULTS`). Their ranges
    have their own tables (`_V03_INTERVALS`, `_COUNTS`, `_WEIGHT_COUNTS`),
    checked after every check of §5.7 and §10.1 in the order of §12.1;
    `_INTERVALS` is unchanged. A count's message shows the value as passed
    (`got 23`, `got np.int64(23)`), like `n_noise_features`.
  - The levels on offer are one private set, `config._AVAILABLE_LEVELS`
    (now 0–3); `LevelPreset` is unchanged.
  - The collision test of §12.2 checks one global set: every root and every
    sub-name of every version must have a distinct CRC-32 key.
  - `sample_features` draws `vehicle_model` and `postcode` through the
    caller's stream factory (`geography.sample_postcodes(stream, ...)`), so
    one sampler serves the portfolio (`features/...`) and the reference
    sample (`ref/...` at d = 1). `reference_sample` calls `sample_features`
    with the counts whose weight is positive (D-084), so the postcodes of
    $R$ use each policy's own latent density normal. A first version
    re-created the `ref/density` generator for that latent; it gave the same
    values and is gone.
  - Inside `sample_features` the counts must be Python or numpy integers
    (`bool` and floats raise `TypeError`): `Knobs` has coerced them already.
  - `start_days` is optional, required iff `covariate_drift` > 0, and
    validated whenever it is given (integer dtype, shape $(n,)$, days
    0–1825). At $\xi = 0$ it is not used and the v0.2 maps run. The
    transports reach the v0.2 draw helpers, ghosts included, through a
    private `_Transport(xi, tau)` (`None` without drift).
  - `sample_noise_features` is unchanged: under drift it standardises the
    drifted base features with the fixed constants of §4.4 and never reads
    the hc columns.
- **Alternatives:** dataclass defaults for the new fields; appending the six
  reals to `_INTERVALS` (checked before the checks of §10.1); a field of
  `LevelPreset` (a public API change); collision checks per key position;
  the seed wrappers `draw_postcodes(seed)` and `reference_postcodes(dgp_seed)`
  inside `sample_features` (a seed argument there); accepting integral
  floats in `sample_features`; refusing `start_days` at $\xi = 0$; drift
  arguments for `sample_noise_features`.
- **Rationale:** every field stays required and the preset table holds every
  value; one expression decides availability in `check_level`,
  `resolve_knobs`, `list_levels` and the "available now" message; the
  global collision check is simpler and stricter, and no collision exists.
  One sampler for `X` and $R$ makes the equality of their hc draws
  structural (a test checks it). `make_task` draws start days for every
  task and can pass them at every knob value, and §12.8 asks for the v0.2
  path at $\xi = 0$ whatever the start days.

## D-110 · 2026-12-16 · Vehicle-model catalogue, sampler and component

- **Decision:**
  - `vehicle_model_catalogue(n)` accepts Python and numpy integers in
    `portfolio.VEHICLE_MODEL_RANGE` = (24, 2000) only; 0, integral floats
    and `bool` are refused there. `world.py` and the baselines import the
    range from `portfolio`.
  - `sample_vehicle_models(stream, brand, n_vehicle_models)` takes the
    `vehicle_brand` column (a categorical or labels) and returns an
    unordered pandas `Categorical` with the catalogue's labels as
    categories; $R$ uses it with a `ref/...` stream factory.
  - `build_vehicle_model` groups the policies of $R$ by the brand of their
    model (`catalogue.brand_codes[codes]`) for the brand means, and raises
    `ValueError` unless that equals $R$'s `vehicle_brand` column ($R$ must
    be nested). Evaluation on `X` still does not check nesting (§12.4).
  - The component computes its $z$ table once per model in `__post_init__`
    (`table`, read-only) and evaluates by lookup; `codes(view)` returns the
    validated codes. `from_dict` recomputes the table with the same
    operations, so the round trip is bit for bit.
  - `from_dict` is strict: exactly the six keys of the card block (missing
    and unknown keys named), an `int` `n_vehicle_models` (not `bool` or
    float), lists of real numbers; the optional keyword `n_vehicle_models=`
    checks the block against the knob.
  - `vehicle_model_codes` reports a missing value as `'vehicle_model' has a
    missing value`, and a label outside the catalogue with the catalogue
    size and the models per brand instead of the list of up to 2000 labels.
    `geography.postcode_codes` gives the same missing-value message.
- **Deviation from the spec:** §12.4 writes the brand mean over the policies
  of $R$ with $b(i) = b$, the brand column of $R$; the code groups by the
  model's brand and requires nesting, which is the same quantity on a
  nested $R$.
- **Alternatives:** group by $R$'s brand column, with or without a check;
  compute $(\psi_{m(i)} - \text{mean})/\text{sd}$ per policy on every call;
  cache the codes in `FeatureView`; the lenient `from_dict` of v0.2 (a
  `KeyError` that `World.from_dict` converts, no type checks); coercing
  integral floats in the catalogue; the message of `category_codes`, which
  lists every label.
- **Rationale:** with the check, the $b(i)$ of the brand means and the
  $b(j)$ of the centring are the same thing, so the effects sum to 0 within
  each brand, and a wiring error (models sampled from another brand column)
  raises instead of building a silently wrong world. Elementwise IEEE
  operations give the same bits per model as per policy, so the table
  equals the spec's formula and a lookup costs about 3 ms per 1 000 000
  policies (§12.4). The coercion of §12.1 belongs to `resolve_knobs`, and 0
  means "no column", not a catalogue.

## D-111 · 2026-12-16 · Postcode geometry, sampler and spatial field

- **Decision:**
  - `insbench/geography.py` imports nothing from insbench except `rng`. It
    repeats `REGIONS` and the region probabilities (the same numpy
    operations as `portfolio._region_probability`), and
    `tests/test_geography.py` checks that both equal the portfolio's bit for
    bit.
  - Sampler: the core `sample_postcodes(stream, region_codes, latent,
    n_postcodes, *, dependence_strength)` returns int64 codes and follows
    the stream-factory convention of `portfolio`; `draw_postcodes(seed, ...)`
    (`features/...`) and `reference_postcodes(dgp_seed, ...)` (`ref/...` at
    d = 1) fix the streams, and `postcode_categorical(codes, n)` builds the
    column. Streams are created in the order `postcode`, `ghost_density`,
    `couple_postcode` (independent streams, so the order cannot change
    values); arrays of length 0 are accepted.
  - Covariance in floats: $u = (\sqrt3\,\delta)/\ell$ with `math.sqrt(3.0)`,
    $C = (1 - \nu)(1 + u)e^{-u}$ evaluated left to right, $\nu$ added where
    $\delta = 0$ exactly (only cell [0, 0] of the torus); the torus distance
    is $h\sqrt{\cdot}$ of an exact integer square. The golden
    `spatial_field` files pin this order.
  - The connectivity test of a cut builds its mask on the bounding box of
    the part being checked (4-connectivity does not depend on the enclosing
    box); "wide" compares the extents of the current cells.
  - `standardise_field` takes the region of each policy of $R$ from the
    geometry of its postcode (`geometry(n).region[code]`), not from $R$'s
    `region` column; the two agree because $R$ draws its postcodes in its
    own regions, and the component is then a function of the postcode
    alone. A region without a policy of $R$ raises `WorldError`.
  - The card block always carries `target`, like the vehicle-model block,
    and `from_dict` is strict: exactly the 12 keys (`ValueError` naming
    missing and unknown keys), numbers only (`bool` and `str` raise
    `TypeError`), optional `n_postcodes=` and `spatial_range=` checks
    against the knobs, `torus == torus_sides(n, ℓ)` in integers, and
    `min_eigenvalue` ≥ ν/4. It does not recompute `min_eigenvalue`, which
    comes from an FFT and may differ in its last bit across platforms.
  - Geometry failures raise `RuntimeError` (a quota of 0, no connected cut);
    for valid $n$ this never happens, and the slow test checks every $n$.
    `geometry()` keeps an LRU cache of 16 entries; the sweeps use the
    uncached builder.
  - Golden files: `spatial_field_n{n}_d0.json` holds the columns `torus`
    (exact) and `exp_field`; `geography_n{n}.json` holds the six columns of
    `postcode_table`.
  - Statistical tests rest on stated standard errors (D-047): the
    postcode shares given the region counts by a Pearson chi-square,
    $|X^2 - df| < 4\sqrt{2\,df}$ with df = 180 (expected counts above 80);
    corr$(Z, U^*)$ within $4(1 - r^2)/\sqrt N$; independence of the
    frequency and severity fields by $T = x^\top y/\sqrt{\operatorname{tr}C^2}$,
    $|T| < 4$; the field variance at ℓ = 0.02 within
    $4\sqrt{2\operatorname{tr}C^2}/n$.
- **Deviations from the spec:** §12.5 gives the correlation at distance ℓ
  as 0.43; the exact value is 0.4350 (0.44 at two digits), so the
  docstrings say 0.435. The slow sweeps took about 15 s (geometry, every
  $n$) and 58 s (eigenvalues, every $n$ and 49 ranges) on the development
  machine, against the "about 35 s" and "about 100 s" of §12.5.
- **Alternatives:** import the constants from `portfolio` (a cycle, since
  `portfolio` imports `geography`), or move them into `geography` (an edit
  of `portfolio` outside the geometry work); return a `Categorical` from the
  sampler; other float orders; the parent cells' bounding box; $R$'s region
  column; a lenient `from_dict` or a recomputed `min_eigenvalue`;
  `WorldError` for geometry failures (the geometry does not depend on the
  world); an unbounded cache, which over the 4 801 valid values of $n$
  could keep hundreds of MB alive.
- **Rationale:** the spec fixes formulas and data, not float operation
  order, file column names or the sampler's signature; these choices pin
  them once, and codes are what the components and baselines need.

## D-112 · 2026-12-16 · Timeline module: constants, transports and period functions

- **Decision:**
  - `insbench/timeline.py` is a leaf: it imports only numpy and
    `insbench.rng`, and keeps private copies of the §4 constants it needs
    (ages 18 and 90, the 73 age steps, vehicle age 30, the fuel logit
    parameters, the density clip [1, 30 000]); a test asserts that they
    equal the portfolio's.
  - The transports `drift_driver_age`, `drift_vehicle_age`, `drift_fuel`
    and `drift_density` are pure maps of the existing draws ($B$, $G$, the
    fuel uniform with the vehicle age used, the v0.2 log density $m +
    1.1Z$) plus τ and ξ; they replace the v0.2 maps at their call sites,
    ghosts included. Passing the log density keeps the v0.2 evaluation
    order, $(m + 1.1Z) + 0.04\,\xi\tau$. The fuel logits keep the v0.2 form
    intercept + slope · (V − centre), bitwise equal to −2.0 − 0.30 (V − 3).
  - `sample_start_days(seed, n)` and `sample_claim_timing(seed, ...)` create
    their streams (`timeline/start`, `claim_times`) themselves, like
    `claims.sample_frailty`; the pure functions (`start_days_from_uniforms`,
    `claim_fractions`, `claim_day_offsets`, `claim_times`) take the uniforms.
  - The period functions (`period_log_rate`, `period_rate`,
    `inflation_factor`, `period_severity`, `frozen_time_truth`) validate the
    period with the rules of `World.lambda_period`, so `World` can delegate;
    `start` may be a scalar (the τ̄ of the frozen-time oracle) or a vector.
  - No silent second clip: φ is `inf` once `expm1` overflows; `period_rate`
    raises `ValueError` if $L \ge \log(\text{largest float})$;
    `claim_fractions` refuses $|z| > 700$; `inflation_factor` and
    `inflate_amounts` raise when a result is not finite.
  - `days_at_risk` clips $365e + \frac12$ to $[1, 2^{62}]$ before the int64
    cast ($2^{62}$ is exact in float64 and far above any span of
    `datetime64[s]`).
  - `out_of_time_split` returns both parts as increasing positions, like the
    random split; for task data that is `policy_id` order.
  - The rule for $n_\text{test}$ lives in `timeline.n_test_policies`, and
    `task._test_count` delegates to it (`task` imports `timeline`; the name
    keeps pytest from collecting a `test_count` function).
  - Dates convert exactly for every `datetime64` unit: values in `D`, `W`,
    `M` and `Y` are bounded before the cast to days; finer units, multiples
    such as `[7h]` included, are converted in integers (value × count base
    ticks is a whole day iff value is a multiple of $T/\gcd(T, \text{count})$,
    $T$ the ticks per day). numpy's cast is not used for them.
- **Deviation from the spec:** the table of §12.8 printed 319.6 for the
  density median at τ = 5, ξ = 1; the exact value is 261.71091 · e^0.2 =
  319.654 (319.7 to one decimal), and the spec now prints 319.7 (D-103).
  The tests still hold 319.6 and allow 0.06 for this value, with a comment.
  The other 14 values match to the printed digits.
- **Alternatives:** importing the private constants and helpers of
  `portfolio` (an import cycle: `portfolio`, `world` and `task` import
  `timeline`); re-implementing the feature draws inside `timeline`;
  precomputing ξτ once; taking a `Generator` or a stream factory; no
  validation in the period functions; clipping silently; `astype` for every
  unit.
- **Rationale:** no stream gains or loses a draw (§12.8), and the
  integration swaps one expression per call site. Inputs outside the range
  of the world coefficients are errors, not values to clip (§12.8: no
  second clip). numpy silently wraps when it casts large `Y` or `M` values
  to days and raises `OverflowError` for attoseconds, while §12.9 requires
  an exact conversion and a clear `ValueError`.

## D-113 · 2026-12-16 · World: five components, shares and the drift world

- **Decision:**
  - The combine order `COMBINE_ORDER` (`lin`, `nonlin`, `inter`,
    `vehicle_model`, `postcode`), `HIGH_CARDINALITY_COMPONENTS` and
    `combine_weights(knobs)` live in `components/_numerics.py`. The public
    `COMPONENTS` stays the three base names.
  - `World` and `SeverityWorld` gain the required fields `vehicle_model`
    and `postcode` (`None` when absent) between `inter` and `sd_eta`;
    `__post_init__` checks that the components present are exactly those
    with a positive weight, their class, target and sizes against the knobs.
    `World.timeline` is a required last field.
  - Descriptions always carry the five component keys (`None` when absent);
    `from_dict` requires them, has no v0.2 fallback, and never draws.
  - Shares (§12.6) by Frisch–Waugh–Lovell on the cached factor of the
    additive design $A$: $\eta$, $z_\text{vm}$ and $z_\text{pc}$ are
    residualised on $A$, the postcode residual is orthogonalised to the
    vehicle-model residual, and each share is its gain in $R^2$. The shortcut
    "additive = 1" applies only when `inter`, `vehicle_model` and `postcode`
    are all absent; absent hc shares are exactly 0.0; without hc components
    the v0.2 operations run, so levels 0–2 are bit-identical. Tests compare
    with an independent dense least-squares fit to $10^{-10}$. The property
    test asserts `interaction` == 0 only when all three are absent (with a
    postcode at level 1 it is a fitted $1 - R^2$, for example 3.3e-6).
  - The hc codes are not cached on `FeatureView`: each evaluation converts
    the column through the component's validation (`lambda_true` and
    `mu_true` together took about 0.4 s on 1 000 000 policies).
  - Drift is a component target, not a truth target: `COMPONENT_TARGETS`
    adds `"drift"` for `lin`, `nonlin` and `inter` through
    `check_target(..., drift=True)`, while `TARGETS` and the strict default
    are unchanged. `build_vehicle_model`, `spatial_field` and
    `build_postcode` call `check_target` without `drift`, and `stream_root`
    gives `drift_<component>` only for `DRIFT_COMPONENTS` as a backstop.
    `LINEAR_SIGNS`, `TARGET_SHAPES` and the nonlin anchors get a `"drift"`
    entry that aliases the frequency's.
  - The drift `inter` takes the base world's terms through
    `build_inter(positions=...)` (zero-based, in selection order; required
    for the drift target, and `select_terms` refuses it);
    `InterComponent.positions` returns them, and the card stores them as the
    existing 1-based `index` of each term.
  - `Timeline(concept_drift, inflation)` and `ConceptDrift` are frozen
    dataclasses in `world.py`, equal by `to_dict`, unhashable, checked
    against the knobs and the base `inter`. In `World.to_dict`, `timeline`
    comes right after `components`.
  - κ: `build_world` reads `timeline.LEVEL_TREND`; `from_dict` accepts any
    stored $|\kappa| \le 1$ and evaluates with it. The calendar constants and
    `horizon_years` are checked (`ValueError` on a mismatch, like
    `log_clip`), and so is `shared` against the hc components with a
    positive weight; `trend_per_year` and `inflation.log_rate` are derived
    and ignored on reading (the precedent of `linear_coefficients`).
  - Beside `lambda_period` and `mu_period`, two internal methods:
    `period_truth(X, start, exposure)` returns (λ, μ, slope) with the
    features read and the components evaluated once, and
    `log_rate_coefficients(X)` returns $(a, b)$. All three accept a scalar
    `start` and validate the period at every knob value. At ζ = 0 the slope
    is zeros, which gives bit-identical claim fractions ($|z| < 2^{-1022}$
    gives $q = v$) and inflation factors.
  - Drift reference statistics: the instantaneous rate $\exp(a + b\tau)$ is
    floored at `MIN_LAMBDA` at τ = T and T/2; `sd_log_lambda_mid` uses
    `moments(log rate)` like `sd_log_lambda`; $\rho_{01}$ and
    $c_\text{end}$ use `np.corrcoef` (`severity._correlation`).
  - The slow directions test runs on the tuning worlds 0–99, levels 1 and
    2, ζ = 1, at the default `n_ref` and 11 times; it asserts the monotone
    directions of the features in no term and reports the driver-age
    valley's unimodality without asserting it.
- **Deviations from the spec:** §12.8 names two internal methods and arrays
  of the length of `X` for `start`; the code adds `period_truth` and
  `log_rate_coefficients` and also accepts a scalar `start` (a superset).
- **Alternatives:** five names in `COMPONENTS`; private weight helpers in
  `world.py` and `severity.py`; optional fields at the end; a dense
  least-squares fit on $[A, z_\text{vm}, z_\text{pc}]$ or a refactored
  factor; `"drift"` in `TARGETS`; a separate `build_drift_inter`; a dict
  field for the timeline; refusing a κ other than `LEVEL_TREND`; checking
  the derived values for equality; ignoring `shared`; only the spec's two
  methods (the task would evaluate the frequency components three times).
- **Rationale:** `COMPONENTS` is public and treated everywhere as the base
  set; one ordered weight mapping serves frequency and severity, and a
  fixed combine order keeps levels 0–2 bit-identical. The shares reuse the
  cached factor, so there is no new factorisation. The strict target checks
  make a drifting hc component impossible, and the drift `inter` draws
  from `drift_inter/term_<kk>` exactly as `inter/term_<kk>` does without a
  `pairs` or `triples` stream. A card stays a complete description of its
  world: `from_dict` reproduces the period truth even after D-107 changes
  κ, while a stored calendar or `shared` that disagrees with the knobs means
  a corrupt or foreign card.

## D-114 · 2026-12-16 · Sparse Poisson engine in code

- **Decision:**
  - Split API: `prepare_problem` runs steps 1–5 of §12.10 once and returns
    an immutable `SparseProblem`; `fit_problem` runs steps 6–9 and can be
    called again with other penalties, a warm start and `warn=False` (the
    inner fits of `PoissonGLMM`); `fit_sparse_poisson` does both.
  - Inputs: one-hot blocks are `OneHotBlock(name, labels, references,
    penalised)`; the codes are a separate list or tuple of integer arrays,
    one per block, so the same blocks serve at predict time (a 2-D array is
    refused with `TypeError`; categorical codes of any integer width become
    `intp`); the penalties are passed per fit, aligned with the blocks:
    `None`, or a dense or scipy sparse matrix.
  - A penalty must be finite, of shape (width, width) and symmetric to
    within $10^{-12}$ of its largest entry; it is then symmetrised exactly,
    $(P + P^\top)/2$, so every Hessian is exactly symmetric. Positive
    definiteness is not checked.
  - The first dense column must be the intercept (every entry 1;
    `ValueError` otherwise), since step 6 starts it at $\log(\sum N/\sum e)$.
  - The step-4 refusal ($n_\text{fit} \le k$, `ValueError`) is raised before
    the D-045 warning of step 2, as in the statsmodels path, so a refused
    fit raises without warning.
  - The D-045 warning reads "`<model>`: the training policies of `<count>`
    column(s) have no claims ([first 10 names] and N more), so their
    coefficients have no maximum-likelihood estimate; they are set to 0
    (their covariance is NaN) and those `<m>` policies are left out of the
    fit"; the covariance clause is left out when the problem has a
    penalised block, which has no covariance.
  - A non-finite Hessian or gradient gives a NaN step, which no step size
    accepts, so the fit stops as not converged; non-finite coefficients
    after the loop raise `RuntimeError`. The HC0 covariance is wholly NaN
    when the unit-diagonal Cholesky factorisation of $H$ fails at the
    estimate or the sandwich is not finite.
  - The HC0 covariance and `hessian_inverse` recompute
    $X^\top\operatorname{diag}(\mu)X\,(+P)$ at the returned estimate rather
    than reuse the Hessian of the last Newton iteration: the estimate is
    $\theta_k$ plus the last step, so the reused matrix would not be the
    Hessian at the estimate (μ differs by up to about $10^{-10}$ relative);
    the saving would be at most 26 × 13 ms = 0.34 s on tuning world 16.
  - `RANK_TOLERANCE`, `_gram` and `_independent` are imported from
    `insbench.ceilings` (read-only), so the rank rule of §8.7 has one
    implementation.
  - `prepare_problem`, `fit_problem` and `fit_sparse_poisson` take
    `stacklevel` (default 3, counted as for `warnings.warn`), so warnings
    point at the user's call of the model's `fit`.
- **Deviation from the spec:** the numbering of §12.10 puts the D-045
  warning (step 2) before the refusal (step 4); the code refuses first. A
  sentence in step 4, "raised before the warning of step 2, as in the
  statsmodels path", would record it.
- **Alternatives:** one function that reruns steps 2–5 on every inner fit;
  the codes or penalties inside the blocks; exact symmetry demanded, or a
  Cholesky definiteness check on every fit; any first column; raising as
  soon as a non-finite step appears; a pivoted pseudo-inverse for the
  covariance; copies of `_gram` and `_independent`;
  `warnings.warn(skip_file_prefixes=...)`.
- **Rationale:** the GLMM changes penalties between fits, and §12.10 wants
  steps 2–5 and their warning once per GLMM fit. A definiteness check would
  cost $O(p^3)$ per fit, and an indefinite penalty shows up in the
  factorisation and its fallback anyway. A wholly NaN covariance matches
  the statsmodels path when it cannot identify the coefficients. Refusing
  before warning keeps both engines alike and lets a refusal surface as the
  `ValueError` under `filterwarnings = error` and in the benchmarks.
  `skip_file_prefixes` needs Python 3.12; the project supports 3.11.

## D-115 · 2026-12-16 · Block-structured weighted Gram matrix in the sparse engine

- **Decision:** the weighted Gram matrices $X^\top\operatorname{diag}(w)X$
  of the Newton Hessian, `hessian_inverse` and the HC0 bread and meat are
  assembled block by block (`_sparse._weighted_gram`). This speed-up
  replaces the runtime rule of §12.7 step 3 (lower `n_postcodes` to 1500,
  then 1000), which the step-3 measurement had triggered (lead decision;
  D-098):
  - $F^\top W F$ (the dense block): a BLAS product of $(wF)^\top F$, then
    $(G + G^\top)/2$;
  - $Z^\top W F$ for all one-hot blocks at once: one sparse-dense product
    through the CSC transpose of the indicator columns (scipy's
    `csc_matvecs` reads the rows of $wF$ in policy order);
  - $Z_k^\top W Z_k$, which is diagonal: `numpy.bincount(codes, weights=w)`;
  - $Z_j^\top W Z_k$, $j < k$: `numpy.bincount` over pairs of codes,
    reshaped, with the "no column" row and column dropped;
  - every off-diagonal block is written together with its transpose, so the
    result is exactly symmetric, with the zero pattern of the sparse
    product.

  The dense block, the per-block codes and the CSC indicators are read once
  from the fitted CSR design and cached in `SparseProblem._layout` (a
  `functools.cached_property`; no signature change): about 7–12 ms once per
  problem plus $n_\text{fit} \times f \times 8$ bytes (63 MB at 160 000 ×
  49). The rank Gram of step 5 keeps `ceilings._gram`, so the rank
  decisions are bitwise those of before.
- **Measured** (tuning worlds at the level-3 preset, and small random
  designs):
  - Step 3 before the change: `PoissonGLMM` took 15.1 and 14.9 s on world
    16 (26 updates), against the 15 s target, and 11.1, 10.2, 7.1 and
    8.2 s on worlds 14, 11, 0 and 5 (single process, 2 BLAS threads).
  - Per call, 2 threads, best of 5: 109–112 ms → 11.3 ms on the GLMM design
    (2 449 columns: 49 dense, 400 + 2 000 one-hot) and 79 → 5.3 ms on the
    flat design (2 270 columns). $Z^\top W F$ alone: 2.9 ms, against
    15.5 ms for CSR @ dense, 17.5 ms for one `bincount` per dense column
    and block, 70 ms for `np.add.at`.
  - Whole fits, interleaved with the old assembly at a load average of 4–5:
    `PoissonGLMM` 18.45 → 7.70 s on world 16 and 9.94 → 3.45 s on world 0;
    the flat `PoissonGLM` 1.81 → 0.87 s and 1.95 → 1.04 s;
    `test_glmm::test_runtime_at_the_level_3_size` 14.2 → 6.5 s. On an idle
    machine a `score_table` row of world 0 recorded 2.9 s for
    `PoissonGLMM`.
  - Results after against before: the same numbers of updates and Newton
    iterations; GLMM fixed coefficients within 9.6e-14 relative, random
    effects within 1.2e-15 relative to max(1, |·|), variance components
    within 3.7e-15, test predictions within 4.6e-15; flat GLM coefficients
    within 2.0e-11 relative, covariances within 2.5e-12 $\sqrt{C_{jj}C_{kk}}$
    with the same NaN pattern. Gram entries agree within 3.2e-17
    $\sqrt{G_{jj}G_{kk}}$ on the world-16 GLMM design and within 3.6e-15 on
    399 random designs, below the bound $2\gamma_{n+1}\sqrt{G_{jj}G_{kk}}$
    (Higham 2002, §3.1, and Cauchy–Schwarz). Accelerate's product was
    bitwise reproducible over 30 repeats and at 1, 2 and 8 threads for a
    160 000 × 49 block.
- **Spec amended:** §12.10 said that the Gram matrices are assembled like
  those of §8.7 (scipy's single-threaded sparse products). It now says so of
  the rank Gram of step 5 only and describes the block-wise
  `_weighted_gram`, with BLAS on the $n \times f$ dense block. Results still
  agree across platforms to rounding.
- **Deviation from the task:** the task asked for a Hessian equal to the
  old one to a relative $10^{-12}$ elementwise; tests require agreement with
  the sparse product within $10^{-12} \sqrt{G_{jj}G_{kk}}$ instead: entries
  that cancel between mixed-sign dense columns reach 6.4e-12 pure relative
  error (about 60 of 6 million entries of the world-16 GLMM design), and
  near-zero off-diagonal covariances of the flat GLM differ by up to 8.2e-7
  pure relative (0.08 % and 0.19 % of the entries exceed $10^{-10}$ on
  worlds 0 and 16), rounding that no summation order can avoid; the old code
  had errors of the same absolute size.
- **Review finding:** agreement to rounding does not carry over to
  decisions at the edge of positive definiteness. On level-3 tuning worlds
  0–2 at 300 and 1 000 policies, 11 of 12 small fits were identical; on
  world 1 at 300 policies `PoissonGLMM()` raised the `RuntimeError` "the
  penalised Hessian is not positive definite at the estimate" before and
  now returns a "converged" fit with every penalty at $10^8$, test
  predictions up to 9.8e110 and a Score of −6.03e109. The module docstring
  says so; what `PoissonGLMM` should do with a separated or near-singular
  fixed part is open (D-117).
- **Alternatives:** keep `ceilings._gram` (about 110 ms per call, 10.5 s of
  a 15 s GLMM fit); the sparse product for $Z^\top WZ$ only (no faster);
  `dsyrk` on $\sqrt w F$ (about 2 ms saved, one more rounding); the layout
  as new `SparseProblem` fields; the block Gram for step 5 as well;
  lowering `n_postcodes` as §12.7 step 3 prescribes.
- **Rationale:** about ten times faster per call, the same sums of the same
  products $w_i X_{ij} X_{ik}$ with only the order of sums over dense
  columns changed, and the level-3 preset keeps `n_postcodes` 2000
  (D-098). The step-5 Gram stays because `dpstrf` pivots on the largest
  diagonal of a unit-diagonal matrix, where ties are common: a rounding
  change there could drop another column of an exactly dependent set and
  change the coefficients, not just round them.

## D-116 · 2026-12-16 · Flat high-cardinality path of `PoissonGLM`, `PoissonGAM` and LightGBM

- **Decision:**
  - The flat fit (`FlatDesign`, `fit_flat_poisson`) is in
    `insbench/baselines/_highcard.py`. `PoissonRegression.fit` dispatches
    and imports `_highcard` inside the function: the engine imports
    `MIN_RATE_RATIO` from `_regression`, so a module-level import would be
    circular. The class hierarchy and the public classes are unchanged.
  - The names `vehicle_model` and `postcode` are schema columns whatever
    their dtype: `extra_numeric_columns` never returns them, so a numeric
    column of such a name raises `TypeError` in `PoissonGLM` and
    `PoissonGAM` and is ignored by `GammaGLM`; LightGBM keeps it numeric
    (the v0.2 rule).
  - An ordered `Categorical` with the right category list is accepted and
    its flag ignored; LightGBM codes an ordered hc column by its position in
    the category list too.
  - Parent maps: brands from `vehicle_model_catalogue(n).brand_codes`,
    regions from the codes of `postcode_table(n)["region"]`, cached per
    (name, n) in an LRU cache of 32 entries as read-only int64 arrays, with
    an assertion that the table's regions are the portfolio's.
  - Validation order at fit: absent or repeated column, dtype
    (`TypeError`), size range, the first category that differs
    (`ValueError`); then missing values from the codes, with their count and
    the first row. At predict the fitted category list is compared first,
    naming both numbers of categories. A list that is a prefix of a larger
    table (the first 399 of 400 labels) is a valid 399-level column, since
    labels are numbered in order; the policies of the lost labels then fail
    as missing values.
  - A numeric column of `X` named like an indicator column
    (`postcode[P00002]`) raises `ValueError`, the rule of `_LinearDesign`.
  - `FlatDesign.matrix` returns the full dense matrix, for checks on small
    data (the fit never calls it); the flat GAM keeps its v0.2 design as
    `FlatDesign.base`, from which `knots` reads the splines.
  - `parent_references` returns an int64 array of length max(parents) + 1,
    −1 for a parent without levels.
  - LightGBM reads a `Categorical` whose categories are exactly the fitted
    ones through its codes (−1 becomes NaN); anything else goes through the
    v0.2 label rule. Levels 0–2 were checked bit-identical.
- **Deviation from the spec (tests):** the model-level equivalence on a
  separated toy design (§12.10: both paths warn and flag the same
  policies) is tested on the engine (`tests/test_sparse.py`), not repeated
  for the models.
- **Alternatives:** an intermediate class `FlatPoissonRegression`, or a
  dispatch override in both `glm.py` and `gam.py`; numeric hc columns as
  extra linear or spline columns (v0.2), or a `TypeError` in `GammaGLM` and
  LightGBM too; refusing ordered categoricals; parents from
  `geometry(n).region` (private) or from the labels (forbidden by §12.10);
  missing values checked before the category list; letting duplicate names
  reach `params`; `NotImplementedError` in `matrix`; always the label path
  in LightGBM.
- **Rationale:** the dispatch stays where the v0.2 fit is, and the import
  runs only on the hc path (`task.py` has a precedent). §12.10 treats a
  user column "under another name" by its dtype and says `GammaGLM` ignores
  the hc columns; the order flag changes neither the codes nor the parent
  map. The category list defines $n$ and the parents, so it is checked
  first. `params` indexed by name must be unique. The LightGBM fast path
  gives the same numbers and avoids an object cast of 160 000 values on
  every fit and predict.

## D-117 · 2026-12-16 · `PoissonGLMM` in code

- **Decision:**
  - A standalone class with `fit` and `predict`, not a subclass of
    `Regression`: it reuses `glm._LinearDesign` (`model="PoissonGLMM"`) and
    the helpers of `_base`. `Regression.__init__` imports statsmodels, and
    `Regression` exposes `covariance` and `std_errors`, which the GLMM must
    not have (§12.10: core dependencies only, no covariance).
  - The final inner fit at the last penalties is warm-started from the last
    inner solution; no extra inner fit runs after the last update.
  - The non-convergence `RuntimeWarning` is issued after the loop and before
    the final fit's own warnings, with the size of the last change: "...
    the penalties still changed by a factor of F at update N (the tolerance
    is a factor of 1.01); the estimates are those at the last penalties".
    Like the D-045 and Newton warnings it points at the caller of `fit`.
  - `n_iter` counts the Newton iterations of the cold fit, the warm inner
    fits and the final fit. Without hc columns there is one engine fit,
    `n_outer` 0, and `converged` is that fit's.
  - The penalties $\lambda I$ and $\lambda_s L_G + \lambda_n I$ are scipy
    CSR arrays. The rook graph (edges, degrees, Laplacian) comes from a
    padded lattice lookup of `postcode_table(n)` `col` and `row`, cached per
    $n$ (LRU 8); the eigenvalue cache is separate (LRU 8) and filled only
    when spatial.
  - Fellner–Schall update: the upper bound whenever not (numerator > 0 and
    denominator > 0), which covers NaN; otherwise the product clipped to the
    bounds. Convergence is measured in natural logs.
  - At predict the fitted hc columns are validated first (the messages of
    the flat GLM), then the fixed design; an hc column present at predict
    but not at fit is ignored, as in `PoissonGLM`. Unlike `FlatDesign`
    there is no check of name clashes between `X` columns and random-effect
    labels, which are not in `params`.
  - `random_effects` Series have an object `Index` of the labels and the
    column as name; `random_effects` and `variance_components` return fresh
    copies; a read-only `spatial` property is added.
  - The engine's `RuntimeError` "the penalised Hessian is not positive
    definite at the estimate" propagates from `fit`. With independent fixed
    columns and positive definite penalties it cannot occur in exact
    arithmetic; it does occur on level-3 tuning worlds at 300 policies
    (D-115), where the benchmarks record it as a failed fit (D-121).
  - Tests: §12.10's "σ within 20 % of the truth" compares with the
    data-generating sd 0.3 of the vehicle-model effects; for the postcode
    block a test adds loose, untuned ranges (`sigma_postcode` of the iid fit
    within a factor 2 of the truth's within-region sd, `rho_postcode` of the
    spatial fit above 0.5, its $\lambda_n$ at the lower bound on the smooth
    toy field). The slow runtime test at the level-3 size allows 30 s, a
    factor 2 over the 15 s target for slower machines and CI runners.
- **Open:** §12.10 names only `ValueError` refusals (such as
  $n_\text{fit} \le k$) for small samples; whether `PoissonGLMM` should refuse a
  separated or near-singular fixed part (for example when the final fit
  also has the "may not exist" warning) is undecided.
- **Alternatives:** inheriting from `Regression` or `PoissonRegression`; a
  cold-started final fit; warning after the final fit; excluding the final
  fit from `n_iter`; dense penalties; the grid from `geography.geometry(n)`
  or from distances; raising on NaN in the update; rejecting unexpected hc
  columns at predict; copying the clash check; treating the `RuntimeError`
  as non-convergence.
- **Rationale:** §12.10 warm-starts every inner fit after the first, and the
  warm start reaches the same estimate in fewer iterations. The warning
  order is chronological, and the size of the last change tells how far the
  fit is from convergence. Sparse penalties keep validation and $P\theta$
  cheap at 2 000–5 000 postcodes. A penalty at its bound contributes 0 to
  the convergence test automatically. A failed factorisation is a failed
  fit, which the documented `RuntimeError` covers.

## D-118 · 2026-12-16 · `PoissonGLMM`: at most 200 penalty updates

- **Decision:** `MAX_UPDATES` in `insbench/baselines/glmm.py` (the limit
  of `PoissonGLMM`) is 200 instead of 50 (lead
  decision, commit a2957f2); spec §12.10 was amended in the same commit (the
  loop limit and the warning after 200 updates).
- **Trigger:** in the step-3 confirmation of D-107 on the tuning worlds,
  world 11 at level 3, setting F, out-of-time split, stopped at 50 updates
  with the penalties still changing by a factor 1.02; with the limit at 200
  it converges at update 57, Score 0.63073 against 0.63060 at 50. It was
  the only non-convergence of that run.
- **Measured** (level-3 tuning worlds, `seed` 0, `split("random", 0.2)`):
  world 0 converges at update 45 at 10 000 policies and 28 at 25 000, and
  world 1 at 31 at 25 000; world 1 at 10 000 policies still stops at 200
  updates without converging (last change a factor 1.03, `rho_postcode`
  0.0033, so $\lambda_s$ is about 0.02, near its lower bound $10^{-2}$), and
  that fit took 47.8 s.
- **Alternatives:** keep 50 and accept the warning; a looser tolerance;
  starting $\lambda_n$ nearer its bound or extrapolating the update in
  $\log\lambda$ (changes of the estimator, not of its safeguard).
- **Rationale:** the limit is a safeguard, not part of the estimator: a fit
  that converges within 50 updates is the same at any larger limit, so
  typical fits (11–26 updates) are unchanged. A non-convergence warning
  fails the warnings test of the drift criterion (D-123), and the one case
  met was close to the tolerance (1.02 against 1.01). The extra cost falls
  only on fits that need more than 50 updates, mostly on small portfolios
  such as the smallest learning-curve sizes, where a fit that never
  converges now runs four times as many updates and is still recorded as
  warned.

## D-119 · 2026-12-16 · Dates in `make_task`, `Task` and `Dataset`

- **Decision:**
  - `make_task` takes the days at risk from the exposure,
    $D_i$ = `timeline.days_at_risk(exposure)` = $\max(1, \lfloor 365 e_i +
    \frac12 \rfloor)$, the period rule of `Dataset` (§12.9), and passes the
    exposure array itself as $e_i$. For task data `exposure` is $D_i/365$ bit
    for bit, so this returns $D_i$ exactly (tests check `days / 365 ==
    exposure`). `Task.__init__` uses the same rule to check that every claim
    offset is in $0, \dots, D_i - 1$, so `Task` and `Dataset` never disagree.
  - The internal `Task` constructor takes `start_day` and `claim_offset` as
    required keywords; `data.start_date` may be `None` or must equal
    `ORIGIN + start_day`. The datasets of a task always build their dates
    from the stored integers.
  - `make_task` evaluates the truth with one call,
    `world.period_truth(features, years(start_day), exposure)`, when
    `concept_drift` > 0 or `inflation` > 0, and runs the v0.2 path
    (`lambda_true`, then $\mu^0$ times the dependence factor) when both are
    0; the slopes go to the claim timing only when `concept_drift` > 0.
    Under drift or inflation the severity components are evaluated twice
    ($\mu^0$ for the amounts and once inside `period_truth`): 200 000
    policies at level 2 with all three drift knobs on took 1.1 s, against
    0.8 s at the preset.
  - `CLAIM_COLUMNS` is the 4-tuple (`policy_id`, `claim_id`, `amount`,
    `claim_date`), the stored order; a private `_REQUIRED_CLAIM_COLUMNS`
    holds the first three.
  - A claim outside its period raises `ValueError` after all the v0.2 claim
    checks, naming how many claims are outside and the first one: its
    index, `claim_id`, date and the policy's period (start to start + D − 1).
  - `by_start_year` loops over the five start years with boolean masks and
    `float(x[mask].sum())`, like the portfolio-wide keys; the year comes
    from `datetime64[Y]` of the start dates, and a claim's year is its
    policy's. A year without policies has `total_exposure` 0.0, `n_claims` 0
    and four `None` ratios.
  - `Task._statistics` returns a deep copy of the cached dict, since
    `by_start_year` is a list of dicts.
  - Golden timeline files hold `data/start_day`, `claims/policy_id`,
    `claims/claim_id`, `claims/claim_date` and both parts of
    `split("out_of_time", 0.2)`; the claim dates are int64 day offsets from
    `ORIGIN` (from the public columns, `days_from_dates`), not the
    within-period offsets $o_m$. `timeline_l{0,2,3}_default.json` exist; the
    drift files `timeline_l{0,2,3}_drift.json` of §12.9 depend on κ and were
    written after its tuning, at κ = −0.12 (D-107, D-125; commit 69250f5).
  - A smoke test on tuning world 0 (`seed` 0, level 0, 200 000 policies)
    asserts only the sign Score(out_of_time) < Score(random) of `Null` for
    frequency, severity and pure premium under candidate settings (the
    margins measured at κ = −0.06 and r_P = 0.20 were 0.169, 0.250 and
    0.121), so it does not break when the drift settings are tuned. It now
    uses the settings of D-107 (κ = −0.12, r_S = 0.10, r_P = 0.15), with
    margins 0.551, 0.250 and 0.056 (commit 69250f5).
- **Deviation from the spec:** §12.8 derives $D_i$ from an integer
  `_exposure_days` split out of `sample_exposure`. The split exists
  (`sample_exposure` returns `_exposure_days(...) / 365`, bit-identical to
  v0.2), but `make_task` uses `days_at_risk(exposure)`, which §12.9 states
  is exact for task data.
- **Alternatives:** calling `portfolio._exposure_days` or keeping $D$ as a
  separate array in `Task`; optional constructor arguments drawn when
  missing; `lambda_period` and `log_rate_coefficients` called separately
  (the frequency components evaluated twice), or the inflation factor
  multiplied in `task.py` (a second copy of `World.mu_period`); the dates
  checked before the policy and count checks; `np.bincount` with weights
  for the yearly sums (sequential summation, which differs in the last bits
  from the pairwise sums of the other keys); a shallow copy; dates as
  strings or as $o_m$ in the snapshots; pinned margins in the smoke test.
- **Rationale:** one rule for the days at risk everywhere, one source of the
  period truth (`World.period_truth`, bit-identical to `lambda_period` and
  `mu_period`), nothing changed at the defaults, the existing claim
  messages kept in their order, sums computed as §12.9 asks, and a `Task`
  that stays immutable when a caller edits a card's statistics.

## D-120 · 2026-12-16 · Card schema 3, coefficient recovery and command line

- **Decision:**
  - `feature_dag(knobs)` depends only on the two counts: the drift entries
    are recorded at every knob value, the hc entries whenever the column is
    in `X` whatever its weight, and `feature_dag(resolve_knobs(L)) ==
    feature_dag()` at levels 0–2. Features in the order `FEATURES`,
    `vehicle_model`, `postcode`, `start_date`. The drifted features keep
    their v0.2 parents (`start_date` is not listed as a parent); their
    `drift` entry is {`rule`, `rates`, `ghosts`}, with the rate keys `rate`,
    or `diesel_rate`, `hybrid_rate` and `hybrid_age_scale` for fuel. The hc
    entries use the key order of the v0.2 categorical entries (`dtype`,
    `categories`, `parents`, `definition`, `parameters`, `coupling`,
    `stream`). There is no top-level drift text: a first version had a
    `covariate_drift` key beside `dependence_strength`, removed because
    §12.11 lists the changes of `feature_dag` exhaustively.
  - The four hc statistics of `calibration["achieved"]` count the categories
    of `X[column]` held by at least one policy, and by at least one policy
    with claims (`bincount` of the codes); `None` when `X` lacks the column,
    which happens exactly when the count is 0.
  - Old cards: a private table gives one sentence per old schema (1: the
    frequency-only layout of 0.1; 2: the layout of 0.2 with 16 knobs, three
    components and three shares, no vehicle models, postcodes or dates),
    followed by the same regenerate instruction. A card without
    `schema_version` is still refused as "not a card (missing keys:
    schema_version)" (D-060), a reading of §12.11's "and so is a dict or
    JSON form without the version".
  - `Card.__str__` prints a list-valued statistic (`by_start_year`) as a
    heading line and one indented line per entry, floats as `.6g` and
    `None` as `n/a`; the JSON form is unaffected.
  - Order of the refusals of `coefficient_recovery`, all before any fit (so
    statsmodels is not needed for the message): the target, the
    linear-weight refusal, the hc weights (naming each positive weight and
    the target), the drift refusals of §12.8, the infinite-variance tail,
    then the model checks. Level 3 is therefore refused by the existing
    linear-weight message; a level-0 task with hc weights gets the specific
    one.
  - Command line: `postcodes.<ext>` is written last (policies, claims,
    truth, `card.json`, postcodes), the order in which §12.11 lists the
    files. A stale `postcodes.<ext>` and postcode files of the other format
    are named in the one existing warning line; they are never deleted.
- **Alternatives:** dropping the drift entries at ξ = 0 or the hc entries at
  weight 0; listing `start_date` as a parent of the drifted features; the
  key order of the first spec draft (categories last); keeping the top-level
  text and adding it to §12.11; counting distinct string labels; one generic
  message for every old version, or the regenerate message for a
  version-less card; the list's `repr` on one line; the hc refusal before
  the weight refusal or folded into it; `postcodes` before `card.json`; a
  second warning line.
- **Rationale:** §12.8 stores the drift rule "at every knob value (the knob
  itself is in `knobs`)" and §12.11 adds the hc entries "when present";
  keeping the v0.2 parents keeps v0.2's topological reading, and the key
  order keeps the card uniform.
  The categories are exactly the catalogue or geometry labels (§12.3), and
  `bincount` is O(n). The old-card messages follow D-060 and D-078: say what
  the card lacks and how to regenerate it; D-060 already fixes the case of a
  missing version, and a test relies on it. The one-line warning contract of
  §10.9 stays (tests expect exactly one line on stderr).

## D-121 · 2026-12-16 · Benchmarks at level 3

- **Decision:**
  - `score_table.py`: levels 0–2 keep the four v0.2 frequency models; level
    3 adds `PoissonGLMM`, `PoissonGLM-nohc` and `PoissonGLMM-iid`
    (`spatial=False`). `--levels` still defaults to 0 1 2 in `score_table`
    and `learning_curves`; `generation.py` defaults to levels 0–3 and prints
    the largest time and peak memory against the 10 s and 2 GB budgets.
  - Row names (lead decision): `PoissonGLM-nohc` (§12.12) and
    `PoissonGLMM-iid`, the same suffix pattern, short headers and no
    parentheses or `=` in JSON keys.
    `PoissonGLM-nohc` is fitted and predicted on new datasets whose `X`
    drops `vehicle_model` and `postcode` (exposure, counts, claims and start
    dates kept) and evaluated on the original test part.
  - A fit or prediction that raises `ValueError` (which includes
    `LinAlgError`) or `RuntimeError` is recorded as a NaN Score with
    `"<type>: <message>"`; a non-finite Score counts as a failure too. A
    finite but absurd Score stays a number: the flat GLM gives real results
    of that size on small level-3 portfolios (its median learning-curve
    Score at 10 000 policies is −7.77e+20), and a cut-off would be
    arbitrary.
  - Every fit runs under `warnings.catch_warnings(record=True)` with
    `"always"`; rows keep the count and the distinct texts (cut to 300
    characters) per model. The level-3 learning-curve table counts worlds
    in three buckets: no warning, D-045 only (every text a `RuntimeWarning`
    matching `have no claims|may not exist`, the tests' pattern), any other
    warning (such as `PoissonGLMM` non-convergence). Refused worlds are
    shown as "refused r" there and not compared; in the score-table
    criteria lines a refused fit counts as "not higher", as in the
    acceptance check.
  - Every row records the five shares from `card.world["reference"]` (also
    under `--ceilings-only`) and, with hc columns, the card's four achieved
    counts plus `train_<column>s_with_claims`, computed in the script
    (§12.12 does not define "hc statistics"). Summaries of levels 0–2 show
    no share rows unless a row has a non-zero hc share; the summaries of
    existing result files are byte-identical.
  - The level-3 criteria lines quote the thresholds of §12.12 and §12.7
    (`L3_MIN_WINS` 18 of 20, `MIN_HC_SHARE` 0.08, and the tuning conditions
    0.12, 0.05 and 0.01); `tests/test_acceptance.py` is the check.
  - Score-table rows store the resolved knobs, and the resume key includes
    them; rows without knobs (before v0.3) still resume, and the summary
    flags a group with mixed knobs.
  - `score_table`, `learning_curves` and `drift_table` refuse a sample seed
    in 1000–1019 or 2000–2019 unless it equals the `dgp_seed` of every world
    run (exit status 2, nothing generated); `realism.py` refuses the worlds
    2000–2019 as well as 1000–1019 and any acceptance seed as `--seed`
    (D-058, D-090). The warnings for overrides on acceptance worlds stay
    warnings.
- **Measured** (tuning worlds): `generation.py` at 1 000 000 policies,
  level 3: 3.21 s and 722 MB (level 2: 3.23 s, 706 MB). `score_table.py run
  --levels 3 --first 0 --last 0 --seed 0` on an idle machine: 14.23 s and
  2.70 GB peak RSS, `PoissonGLMM` 2.9 s, `PoissonGLMM-iid` 3.1 s.
- **Deviations from the spec:** §12.10 and §12.12 name only `ValueError`
  refusals; the scripts also record a `RuntimeError` (for example
  `PoissonGLMM` at 300 policies, D-117) so that one fit cannot abort a run.
- **Review findings:** the first versions counted every warning as
  "warned" (§12.12 asks for D-045 warnings separately), let score-table
  rows of an old preset resume silently, allowed acceptance sample seeds on
  tuning worlds, and left `realism.py` open on 2000–2019; all four are
  fixed as above.
- **Alternatives:** `PoissonGLMM` at every level (equal to `PoissonGLM` to
  rounding without hc columns, at a cost, and new resume keys); a
  `--models` option; `PoissonGLMM(spatial=False)` or `PoissonGLMM-nospatial`
  as the name; a model wrapper that drops the columns; catching only
  `ValueError`; matching only D-045 texts; reading the private
  `task._world.reference`; shares at every level; leaving refused worlds
  out of the criteria counts; a Score threshold for failures; documenting
  that a preset change needs a new file.
- **Rationale:** the scripts measure the stage without changing what v0.2
  reports, a long run finishes and shows its failures, the card is the
  public source of the shares (0.04 s at level 3 and 200 000 policies), and
  a provisional preset cannot silently mix with rows of another one.

## D-122 · 2026-12-16 · `benchmarks/drift_table.py`

- **Decision:**
  - The drift settings and model lists are module constants in one place
    (`SETTINGS`, `R_S`, `R_P`, `P_CONCEPT_DRIFT`, `TARGET_SETTING`,
    `MODELS_BY_TARGET`, `LEVEL_3_MODELS`), which
    `tests/test_acceptance_drift.py` reads; their values are those of D-107.
    κ is always read from `insbench.timeline.LEVEL_TREND`.
  - `--level-trend K` (screening only) sets both `insbench.world.LEVEL_TREND`
    and `insbench.timeline.LEVEL_TREND` around each `make_task` and restores
    them; every row checks that the world holds K (`ConceptDrift.kappa`) and
    raises `RuntimeError` otherwise. Patching `timeline` alone does not
    reach the world, since `world.py` imports the name (checked).
  - `P_CONCEPT_DRIFT` is a constant; `check_setting` refuses setting P with
    `concept_drift` > 0 whenever the effective κ ≤ 0 (exit status 2 on the
    command line), the "must not cancel" rule of §12.12. The κ > 0 variants
    of P are screened with `--overrides` and `--level-trend`.
  - Models are class names built by `build_model(name, target)` (`Null`
    with the target, the others with their defaults); `models_for(target,
    level)` drops `PoissonGLMM` below level 3.
  - The frozen-time oracle takes τ̄ as the unweighted mean of $k_i/365$ over
    the training part of each split and predicts with
    `World.lambda_period`, `mu_period` or the product of `period_truth`
    (through `task._world`).
  - The resume key holds the level, `dgp_seed`, sample seed, sampling,
    setting, effective overrides, all resolved knobs, effective κ, mode and
    models; rows at `concept_drift` 0 resume whatever κ is.
  - On the acceptance worlds (2000–2019 and 1000–1019) only the protocol
    runs: another sample seed, a seed range, overrides, a level trend and
    `--proxies-only` are refused (`ValueError`, exit status 2).
  - `--seeds A-B` rows are labelled "seed range". The summary computes, per
    setting, overrides, κ, mode, level and model, the sd (ddof 1) of the
    paired margin over the sample seeds, pooled over worlds as the mean
    variance, with its 90 % chi-square range; when the same file holds a
    matching world group, it adds the step-3 confirmation of §12.12 (ΔS ≥ 4
    sd for every model in every world, with the smallest ΔS/sd).
  - `--overrides` is merged over exactly one `--setting`, and the drift
    knobs are coerced to float, so the inputs 1 and 1.0 give one row.
  - `_scored` catches every exception: the Scores become NaN with the error
    text, the model is listed under `failures`, and a non-finite Score
    counts as an error. Warnings are recorded, deduplicated with counts and
    cut to 300 characters, per model and split.
  - The Gini ratio and the overall calibration ratio are stored per split
    and printed side by side as "random / OOT", a reading of §12.12's "out
    of time against random". Workers use the spawn context and one BLAS
    thread each.
- **Deviations from the spec:** "`--setting F|S|P` (or explicit overrides)"
  is implemented as overrides on top of one setting, which always fixes the
  target and its models. Added beyond the Implementation list of §12.12:
  `--seeds` (alias `--seed-range`), `--level-trend`, the acceptance-world
  guard, the resolved knobs in the resume key and the confirmation line.
- **Review findings:** the first `R_P` (0.20) was not the candidate the
  screen selects (D-107); the guard checked only `dgp_seed`, so acceptance
  sample seeds were allowed on tuning worlds; one fit that raised aborted a
  whole pool run. All three are fixed as above.
- **Alternatives:** patching only `timeline.LEVEL_TREND` (ineffective); a κ
  argument or knob in the library (§12.8: κ is not a knob); deriving P's
  `concept_drift` from the sign of `LEVEL_TREND` (would change the
  acceptance setting silently when κ is retuned); names such as
  `Null(severity)`; an exposure-weighted τ̄; the resume key of
  `score_table` (overrides only); only warning on acceptance worlds, or
  refusing them entirely as `realism.py` does; a separate confirmation
  command; explicit overrides that replace the setting; ratios OOT/random
  of the Gini and calibration values.
- **Rationale:** the tuning rule and the acceptance test read one source of
  settings; a κ override cannot fail silently; the provisional preset and κ
  change during tuning, so rows computed before a change must not be
  reused; the stage report needs the protocol on 2000–2019 while the tuning
  options must never touch those worlds (D-090, D-107); step 3 of the
  tuning rule lives in one file and one summary.

## D-123 · 2026-12-16 · Acceptance tests of v0.3

- **Decision:**
  - `tests/test_acceptance.py` gains the level-3 table on
    `ACCEPTANCE_WORLDS_V03` (2000–2019): each world is generated once
    (cached), the two hc shares are read from the card, and `Null`,
    `Oracle`, the flat `PoissonGLM`, `PoissonGLMM()` and `PoissonGLM`
    without the hc columns (`dataclasses.replace` with `X` dropping them in
    both parts) are fitted and scored on `split("random", 0.2)`. On failure
    a test prints the per-world table (both shares and their sum, the five
    Scores, both gaps, warning counts, seconds, medians), then every
    warning.
  - Warnings are recorded, not raised: D-045 `RuntimeWarning`s (`have no
    claims|may not exist`) are expected for the flat `PoissonGLM` at level
    3, and in the drift module for `PoissonGLM` and `PoissonGAM` when `X`
    has hc columns. Any other warning, or an exception (recorded with a NaN
    Score), fails a dedicated test (`test_level_3_fits_warn_only_...`,
    `test_drift_fits_warn_only_...`), while the criteria tests still
    evaluate and print their tables.
  - The sanity bounds of §9 extend to level 3: `Oracle` == 1 and `Null` in
    [−0.05, 0) (`NULL_SCORE_FLOOR`); the test asserts that the level-3
    preset keeps $s \ge 0.3$, on which the floor's argument (D-047) rests.
  - Unchanged data: `UNCHANGED_DATA` maps each of the eight rows of §12.12 to
    (overrides, columns `X` gains, bit-identical outputs, changed outputs),
    parametrised over level × row (24 tests) with a cached base task per
    level. The column order of `X` is checked as `FEATURES` + added + rest.
    Row 3 (`spatial_range` 0.3) checks that the card differs only in
    `card["knobs"]` and `card["world"]["knobs"]`.
  - The drift criterion is its own module, `tests/test_acceptance_drift.py`
    (D-124). It loads `benchmarks/drift_table.py` lazily by path
    (`importlib`, relative to the test file) on its first use and restores
    `os.environ` afterwards, because the script sets the OMP and BLAS thread
    variables to 1 at import. Each (level, world, setting) is generated
    once; both splits are fitted and scored, plus `Oracle`; an exception
    gives a NaN Score, which fails.
  - `test_drift_settings_follow_the_spec` checks the structure of the
    drift settings and model lists against §12.12 (F = 1/1/0 with κ ≠ 0; S
    with `concept_drift` 0 and inflation > 0; P with inflation > 0 and
    `concept_drift` 1 only if κ > 0; `PoissonGLMM` at level 3 only), fixes
    no tuned value, and runs in the fast suite.
- **Spec amended:** §12.12 placed the drift criterion in
  `tests/test_acceptance.py` and named no warning rule for it; it now puts
  it in `tests/test_acceptance_drift.py` (D-124), which "does what the
  level-3 table does", so the level-3 warning rule applies. Row 3 of the
  unchanged-data table said "only `knobs` in the card"; it now names both
  `knobs` and `world["knobs"]`.
- **Deviation from the spec:** rows 4–6 assert only the changes the table
  lists (row 6 says nothing about `bonus_malus`, `vehicle_brand`, `area` or
  the noise columns; rows 4 and 5 do not assert that amounts change).
- **Alternatives:** `pytest.warns` or `filterwarnings = error` inside the
  row (the first warning would kill the table and its diagnosis); ignoring
  warnings; importing the benchmark at module level (every fast-suite
  collection would import it and change the thread variables of the whole
  session); copying the settings into the test (two sources); reusing the
  helpers of `tests/test_level3.py` and `tests/test_drift_task.py` (couples
  test modules); one test per level with all rows inside; printing `Null`
  and `Oracle` without asserting.
- **Rationale:** the spec expects the D-045 warning of the flat GLM and asks
  for it to be recorded; treating every other warning as a failure keeps
  the strictness of `filterwarnings = error`. The unchanged-data table
  mirrors the spec row by row, and negative checks confirmed that a wrong
  "same" or "changed" entry, a missing added column and an extra card change
  are each detected. On tuning worlds the level-3 `Null` Score was between
  −0.0009 and −0.00004.

## D-124 · 2026-12-16 · Opt-in gates `--runv03` and `--rundrift`, and the nightly jobs

- **Decision (lead decisions):**
  - The drift criterion lives in `tests/test_acceptance_drift.py`, marked
    `slow`, `drift` and `v03_acceptance`, and is skipped unless `--rundrift`
    is given. The marker is found with `get_closest_marker`,
    so test names that contain "drift" are not affected.
  - Every test on the pre-registered worlds 2000–2019 carries the marker
    `v03_acceptance` and is skipped without `--runv03`: the five level-3
    tests, the 1 000 000-policy frequency check, the 24 unchanged-data cases
    and the 12 drift criterion tests (`-m v03_acceptance` collects 42, `-m
    drift` 12). They need `--runslow` as well, and the drift criterion also
    `--rundrift`, so a routine `pytest --runslow` never generates or scores
    worlds 2000–2019.
  - `nightly.yml`: the `slow` job keeps its content (timeout 60 min) and
    skips the drift module; a new job `drift` (ubuntu-latest, the same setup
    steps) runs `python -m pytest --runslow --rundrift -m drift` with a
    timeout of 240 min. Both pass `--runv03` once D-098 and D-107 are
    recorded in `docs/decisions.md`; they were added together with D-125.
  - This settles the §11 item on the runtime of the drift criterion (own
    marker and job).
- **Measured** (tuning worlds, during implementation): the drift criterion
  took about 80 s per world over the four levels on an idle 10-core laptop
  (about 27 min for 20 worlds) and 24–67 s per level under load (about 1 h),
  with a peak RSS of 4.9 GB at level 2 (`PoissonGAM`); the level-3 table
  about 5 s per world idle and up to 30 s under load; the level-3 frequency
  check 1.7 s and 0.8 GB.
- **Review finding:** before the gate, `pytest --runslow` collected the
  level-3 and unchanged-data tests on 2000–2019 with no extra flag, and
  AGENTS.md listed `--runslow` as a routine command, while the tuning they
  depend on (D-098, D-107) was not yet recorded in the repository and
  §12.12 fixes the settings "before any acceptance run". The unchanged-data
  tests are gated too because they generate world 2000.
- **Incident:** while the gate was being checked, `pytest --runslow
  tests/test_acceptance.py -k "level_3 or unchanged"` also matched the v0.2
  test `test_severity_knobs_leave_the_frequency_unchanged[0-2]` and ran it
  on `dgp_seed` 1000 at levels 0–2. It is a data-invariance check that fits
  and scores no model; no other command generated or scored 1000–1019 or
  2000–2019.
- **Spec amended:** §12.12 now describes both gates ("Markers and
  options", "Nightly CI") and gives the measurements above next to its
  runtime estimates.
- **Open:** the help texts of the marker `drift` in `pyproject.toml`
  and of `--rundrift` in `tests/conftest.py` still say about 45 min and
  about 4 GB, while the measurements give 27 min to about 1 h and 4.9 GB.
- **Alternatives:** the drift criterion in `tests/test_acceptance.py` under
  `--runslow` (the slow job would grow from about 6 min to about 1 h and
  peak near 5 GB); running it only through `drift_table.py` (no CI check);
  parallelising inside the test; asking agents not to run `--runslow`
  (cannot be enforced); gating only the level-3 tests; reusing
  `--rundrift` for the gate; a 120 min timeout or a split by level now.
- **Rationale:** a separate job keeps the slow job's runtime and memory as
  they were. One marker over everything on 2000–2019 is a simple rule, easy
  to lift once the settings are recorded, and protects the pre-registered
  worlds from routine runs. The 240 min timeout leaves room for runners
  with far fewer cores than the laptop; the first real run is to be
  watched, and the job split by level if needed.

## D-125 · 2026-12-16 · Drift tuning: candidate list continued after it was exhausted

Revises step 1 of the tuning rule of D-107 (spec §12.12) after its list of
κ was exhausted.

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): κ = −0.12
(`insbench.timeline.LEVEL_TREND`) is frozen for major 1 as it stands, a
stress setting without a source ("frozen, no source" in
`docs/calibration.md`, a line in `docs/limitations.md`). This is the
confirmation that "Consequences" below asks for.

- **Decision:** all eight listed κ candidates of D-107 were tried in order
  without a confirmation: −0.04, +0.04 and +0.06 fail the screen; −0.06,
  −0.08, −0.10, +0.08 and +0.10 pass it but not the confirmation (ΔS ≥
  4·sd_{m,L} for every model in every world). Following step 4 of the rule
  ("the drift design is revisited, not the criterion"), the negative
  candidates are continued in steps of 0.02, κ ∈ −0.12, −0.14, −0.16,
  −0.18, −0.20, each screened and confirmed as in D-107; if none is
  confirmed, the owner is asked. The continuation and its stopping point
  were fixed before the confirmation of −0.12 was seen. −0.12 passes the
  screen (smallest proxies 0.2712 for `Null` and 0.1355 for the frozen-time
  oracle) and is confirmed (smallest ratio 4.7, at level 0 for
  `PoissonGLM` in world 5 and at level 3 for `PoissonGAM` in world 2), so
  κ = −0.12 (`insbench.timeline.LEVEL_TREND`, commit 69250f5); the full
  record is in D-107. The criterion, the screen threshold 0.02, the 4-sd
  rule and the noise protocol (`dgp_seed` 0, `seed` 1–20) are unchanged.
  r_S = 0.10 and r_P = 0.15 were confirmed with the lists of D-107 and are
  unchanged; P keeps `concept_drift` 0 because κ < 0. The drift golden
  snapshots `timeline_l{0,2,3}_drift.json` (spec §12.9, §12.11) were
  written at κ = −0.12 in the same commit (additions only, D-077).
- **Alternatives:**
  - Relaxing the 4-sd rule or the noise protocol (fewer seeds, a smaller
    multiple): refused; invariant 9 and AGENTS.md forbid relaxing a
    threshold to make a criterion pass.
  - Positive κ beyond +0.10: at +0.08 and +0.10 the confirmation failed at
    level 3 (smallest ratios 1.0 and 1.9, both for a flat model), where the
    flat `PoissonGLM` and `PoissonGAM` are noisy (at κ = −0.12 their level-3
    sds are 0.0719 and 0.0712, against 0.0230 for `PoissonGLMM` and 0.0257
    for `LightGBMPoisson`); and the screen margins on the positive side are
    far smaller (`Null` at level 0: 0.0204 at +0.08 against 0.1368 at
    −0.08), because a rising level works against the falling frequency of
    the drifting portfolio.
  - Asking the owner before continuing: step 4 of the rule already says
    what to do when no candidate passes (revisit the design, keep the
    criterion), and the continuation stays in the pre-registered direction
    and spacing with a fixed stopping point at which the owner is asked;
    the owner confirms the result in the stage report instead.
  - Changing the F setting (`covariate_drift` or `concept_drift` below 1):
    a larger revision of the design than continuing the one constant that
    §12.8 tunes, with no measurement suggesting it would help.
- **Rationale:** on the negative side the margin/sd ratio rose with |κ|:
  the worst level-0 ratios were 1.6, 3.0 and 3.2 at −0.06, −0.08 and −0.10,
  while the positive candidates failed at level 3, where the flat models
  are noisy. Continuing the negative candidates is the smallest change that
  follows this evidence. The continuation and its stopping point were fixed
  before the −0.12 confirmation was seen, so the result did not choose the
  rule.
- **Consequences:** κ = −0.12 is a strong stress trend: at `concept_drift`
  1 the frequency level falls to exp(−0.12·6) ≈ 0.49 of its start over the
  horizon; on the tuning worlds under setting F the expected frequency of
  the policies that start in 2025 is about 0.55 of that of 2021
  (calibration.md). It stays provisional in the sense of D-091, a setting
  for the drift criterion and not a calibrated trend. The owner is asked to
  confirm it in the stage report. With D-098 and D-107 recorded, the
  condition of D-124 for `--runv03` in the nightly jobs is met, and both
  jobs `slow` and `drift` now pass it.

## D-126 · 2026-12-16 · Data model and public API of tasks with defects — owner-approved

Amends D-037 (the identity rule, on defect tasks only).

- **Decision** (spec §13.8, §13.6, §13.11):
  - `Task.data` and both split parts are the observed records. The split is
    decided on policies with the v0.3 draws; the training part holds every
    record of its policies, the test part only the original record of each
    test policy.
  - `evaluate`, `evaluate_severity`, `evaluate_pure_premium`, `truth` and
    `ceilings` read the clean exposure, counts and truth by policy position.
  - On defect tasks the identity check compares the id, `claim_count`
    (0 for a copy) and `start_date`, not exposure; other tasks keep v0.3's.
  - New public `Task.clean_data(on)`; the CLI writes `policies_clean.<ext>`
    when a defect knob is positive; `Card.corruption` (last field, keyword
    default `None`) and card schema 4, schemas 1–3 refused (D-060).
  - The four eligible integer columns become float64 with NaN iff
    `missing_rate` > 0. No `Task.defects` in v0.4.
- **Alternatives:** (b) plus `Task.defects(on)`, a per-cell map; (c) no
  `clean_data` and no clean file; (d) clean `Task.data` and parts, observed
  data from a new accessor; comparing exposure in the identity check
  (rejects a user's cleaned exposure); nullable `Int64` (`pd.NA` breaks
  numpy and statsmodels).
- **Rationale:** the owner's decision of 2026-12-16 (OQ1 a): the smallest
  API that keeps the clean truth separately and lets users compare clean with
  observed data. Evaluation never reads `on.exposure`, so the check does not
  need it, and the Excess identity holds on the observed parts (D-135).

## D-127 · 2026-12-16 · Baselines handle defects internally — owner-approved

Amends the contracts of spec §8.6, §10.8 and §12.10 (a missing value raises
`ValueError`).

- **Decision:** every baseline handles missing values, invalid values and a
  recorded exposure above 1 internally, by the rules of D-141 (spec §13.9).
  The rules act only on a cell or row that carries a defect, so results on
  data without defects (levels 0–3, every task with the defect knobs at 0)
  stay bit-identical to v0.3. The documented `ValueError` on NaN becomes this
  handling; unknown labels still raise. This is a behaviour change, listed
  in the stage report, not a relaxed threshold; the tests that pin the
  `ValueError` on NaN are rewritten.
- **Alternatives:** (b) the same, opt-in through a keyword
  `missing="raise"|"impute"` (default `"raise"`); (c) strict baselines plus a
  public wrapper `insbench.baselines.Prepared(model)`; (d) strict baselines,
  preprocessing only inside `benchmarks/`.
- **Rationale:** the owner's decision (OQ3 a). Without it the level-4
  quickstart raises and L4.1 cannot hold. The cost, an accidental NaN on a
  clean level imputed silently instead of raising, is recorded in spec §11.

## D-128 · 2026-12-16 · Renewals and cancellations deferred again — owner-approved

Amends D-087 in timing only.

Amended by D-157 (2026-12-17) in timing only: v1.0 has no renewals and no
cancellations either; both stay deferred beyond 1.0 (spec §14.12), and the
recorded designs of spec §11 are kept. Within major 1 they can enter only
as knobs whose defaults leave every earlier output bit-identical (D-176,
D-177).

- **Decision:** v0.4 has no renewals and no cancellations: no knob
  `cancellation_rate`, no stream `exposure/cancel`, exposure stays the §4.5
  draw independent of the features (D-021). Spec §11 records the exact
  cancellation design (thinning of claims drawn on the scheduled term,
  division-free cancelled days, γ_V ≤ 0, the inception alternative) and the
  renewals analysis (lemma C1–C3: fresh Θ per period is oracle-safe but adds
  no signal, a claim-driven bonus-malus breaks C1, a persistent Θ breaks
  C2). Renewals go to a post-1.0 experience-rating track.
- **Note to D-087:** with a gamma Θ (mean 1, variance φ) the credibility
  oracle of the frequency has a closed form, E[N_t | x, N_{<t}] =
  e_t λ_t (1/φ + Σ_{s<t} N_s) / (1/φ + Σ_{s<t} e_s λ_s), so D-087's "no closed
  form" does not hold for the frequency; it holds for the severity when
  `freq_sev_dependence` ≠ 0, and such a truth still depends on the split.
- **Alternatives:** (b) an override-only `cancellation_rate`, off at level 4
  (amends D-021 and D-087); (c) as (b), on at level 4 (ω 0.15); (d) a
  feature-dependent full-year probability (inception) instead of a hazard.
- **Rationale:** the owner's decision (OQ4 a). At the proposed setting the
  Score loss of an exposure-ignoring model was about 0.004 (level 2,
  `dgp_seed` 0), below the Score noise; the design's vehicle-age sign
  contradicts freMTPL2 (D-132); and v0.4 is already large.

## D-129 · 2026-12-16 · v0.4 acceptance criteria and worlds 3000–3019 — owner-approved

Extends D-085 and D-090.

- **Decision** (spec §13.12): on `dgp_seed` 3000–3019 with `seed` =
  `dgp_seed`, level 4, 200 000 policies, each task against its twin (the
  defect knobs at 0):
  - A1: corruption off = v0.3 bit for bit; A2: defects change only the
    observed data; A3: metrics use the clean truth (`Oracle` scores 1 on
    observed parts, evaluation on `test` equals that on `clean_data(test)`);
  - L4.1: every baseline fits and predicts on observed data, both splits;
  - L4.2: Score(observed) < Score(clean) in ≥ 18 of 20 worlds for
    `LightGBMPoisson`, `PoissonGLMM`, `PoissonGLM` and `PoissonGAM` without
    the hc columns, `GammaGLM` (severity) and `LightGBMTweedie` (pure
    premium); the flat GLM and GAM are reported only;
  - L4.3: every structure present; a frequency check, ΣN/Σe within ±2 % of
    Σeλ/Σe. Tuning on 0–99 with D-107's 4-sd confirmation (D-140); the
    criteria on 1000–1019 and 2000–2019 must still hold.
- **Alternatives:** (b) the same on 2000–2019; (c) only A1, A3 and L4.1;
  L4.2 including the flat GLM and GAM (their drop is noise of either sign);
  a 2-sd confirmation; the frequency check against `target_freq` (not the
  reference under concept drift).
- **Rationale:** the owner's decision (OQ8 a), the D-085/D-090 precedent:
  agents probed tuning worlds while designing, so fresh worlds (invariant 9).

## D-130 · 2026-12-16 · Duplicates as zero-claim copies with offset ids — owner-approved

- **Decision** (spec §13.7): policy i has one copy iff u_i < δ
  (`corruption/duplicates`). The copy is its observed original record (X̃
  with its errors and NaN, ẽ, `start_date`) re-keyed without its claims:
  `claim_count` 0, no claim rows, id `COPY_ID_OFFSET` + i = 10⁹ + i, placed
  right after the original. Originals keep ids 1..n, counts and claims.
  `n_policies` counts distinct policies; `make_task` refuses `n_policies` ≥
  10⁹ when `duplicate_rate` > 0. Copies appear only in `Task.data` and in
  training parts; a copy's truth is its policy's. `Dataset` and D-078 are
  unchanged.
- **Alternatives:** (b) exact copies with their claims under offset ids (the
  cross-validation leak trap; freMTPL2 supports δ ≤ 0.001 only); (c) exact
  copies sharing the `policy_id`, `Dataset` relaxed (amends D-078); (d) exact
  copies renumbered 1..R with an `original_id` in `truth`; copies appended
  at the end (not prefix-stable); copies of test policies in the test part
  (breaks the pairing across δ).
- **Rationale:** the owner's decision (OQ2 a). freMTPL2's exact twins are
  claim-free and at most 1.37 % of its rows with claims have a zero-claim
  twin (D-132); ids stay unique, copies are prefix-stable and nested across
  δ, tasks pair by id, and a count of 0 does not depend on N (oracle-safe).
  Ids reveal copies, as identical records do in any scheme: duplicates test
  deduplication hygiene, not estimation.

## D-131 · 2026-12-16 · Knob `exposure_error_rate`; recorded exposure above 1 — owner-approved

Amends the overview's exposure property (features table, property-test row
and glossary): "clean exposure ∈ (0, 1]; recorded exposure ∈ (0, 448/365]";
also spec §1, §4.5 and the period check of §12.9.

- **Decision** (spec §13.5): a new knob `exposure_error_rate` ε, real in
  [0, 1], default 0, per policy, appended after `duplicate_rate`, with two
  enlarge-only forms: `full_term` (D̃ = 365) and `overlap` (D̃ = D + O, O ∈
  1..83 days). Recorded days are at most 448, so ẽ ≤ 448/365 ≈ 1.2274; the
  clean exposure stays in (0, 1] and is what the truth, the claims and the
  evaluation use. Every claim date stays in the recorded period, so `Dataset`
  accepts the observed data unchanged.
- **Alternatives:** (b) `full_term` only (ẽ ≤ 1, no overview change); (c)
  exposure as one more eligible field of `error_rate`; (d) no exposure
  artefacts in v0.4; the designs' `hundredths` (a near no-op) and
  `two_terms` (far more excess exposure than freMTPL2); shrinking forms
  (claims outside the recorded period, zero exposure).
- **Rationale:** the owner's decision (OQ5 a). Exposure above 1 is the
  exposure artefact visible in freMTPL2 (0.181 % of rows, D-132).

## D-132 · 2026-12-16 · freMTPL2 aggregates as sources; v0.4 provisional constants — owner-approved

Extends D-091 to v0.4.

Amended by D-177 (2026-12-17, the owner's freeze decision): every
*(prov.)* constant of this entry is frozen for major 1 as it stands, with
the status "frozen, no source" in `docs/calibration.md` and a line in
`docs/limitations.md`; the freMTPL2 aggregates keep the status `sourced`.

- **Decision:** freMTPL2 aggregates computed locally may be cited as sources
  in `docs/calibration.md`: the duplicate shares and the 1.37 % bound for
  rows with claims; the sentinel spikes at 99/100 (`DrivAge`, `VehAge`);
  exposure above 1 on 0.181 % of rows, with a mean excess of 0.114 years;
  the bonus-malus = 100 share; the exposure patterns by vehicle age (for the
  deferred cancellations). OpenML 41214 lists CC0; the CASdatasets original
  is GPL (≥ 2). Only derived aggregates are cited, the data are never
  committed, and calibration.md gives for each the OpenML id and the exact
  filter, reproducible by a reader. Every other new constant is *(prov.)*
  (spec §11): the MAR weights and directions, κ_M 0.8 and the MNAR
  directions, equal block rates, equal form shares, the defaults 100 and 0,
  the density factor 100, `full_term`, every level-4 value and the tuning
  thresholds.
- **Alternatives:** (b) everything provisional, no freMTPL2 numbers in
  calibration.md; (c) sources supplied by the owner.
- **Rationale:** the owner's decision (OQ9 a). AGENTS.md requires approval
  for calibration numbers without a source; freMTPL2 is the only open data
  on these defects, and the stated filters make each number checkable.

## D-133 · 2026-12-16 · v0.4 knobs, units, ranges, order and card schema 4

Amended by D-217 (2026-12-22): the 30th knob `world_structure` was removed
before `1.0.0rc1`; there are 29 knobs and card schema 4 (D-226).

Amends D-092 (`FUTURE_KNOBS`) and D-060 (schema 4).

Amended by D-171 (2026-12-17): a 30th knob, `world_structure`, is appended
after `exposure_error_rate` (`KNOB_NAMES` 29 → 30), object-valued,
`"narrow"` at every level; card schema 5 (D-178).

- **Decision** (spec §13.1):
  - five knobs appended after `inflation` (`KNOB_NAMES` 24 → 29), defaults
    off: `missing_rate` [0, 0.5] and `error_rate` [0, 1], per eligible cell;
    `missing_mechanism` ∈ `MISSING_MECHANISMS = ("MCAR", "MAR", "MNAR")`,
    case-sensitive, with a did-you-mean hint, always validated, no effect at
    rate 0; `duplicate_rate` and `exposure_error_rate` [0, 1], per policy;
  - coercion of §5.7; checked as a fifth step after the v0.3 checks, in knob
    order; no cross-constraint; the `n_policies` bound of D-130;
  - observation knobs change the observed records only (the world, R, β₀,
    the clean portfolio, the truth, the claims and the split policies do
    not depend on them);
  - `FUTURE_KNOBS` becomes empty, its mechanism kept and tested by
    monkeypatch; level 4 available; `list_levels` gains five columns; card
    schema 4 (D-142).
- **Alternatives:** `error_rate` per record with exactly one field (a
  column's share would depend on the number of eligible columns); a missing
  share over all cells or over rows (changes with `n_noise_features`);
  `missing_rate` up to 1 (π could exceed 1, since ψ < 2); a case-insensitive
  mechanism; removing `FUTURE_KNOBS`.
- **Rationale:** one unit for both cell rates keeps each column's share equal
  to the rate; the defaults reproduce v0.3 (D-008).

## D-134 · 2026-12-16 · Streams of v0.4

- **Decision** (spec §13.2): sub-streams of the registered sample root
  `corruption` only; no new root, so `rng.STREAMS` and
  `rng_raw_streams.json` stay byte-identical. `corruption/errors/<column>`
  (ρ > 0, eligible column present) and `corruption/exposure` (ε > 0) spawn
  three children (select, form, value), one `random(n)` each, drawn even
  when a form does not read it; `corruption/missing/<block>` (p > 0, block
  present) and `corruption/duplicates` (δ > 0) draw one `random(n)`. Each is
  created only when used (D-024), in the order errors (X order), exposure,
  missing blocks, duplicates. Draws have length n, indexed by policy; copies
  have none. Every flag is 1[u < rate] on a rate-free uniform, so defects
  are nested across rates, prefix-stable, independent of `dgp_seed`, of the
  other defect knobs, and of `n_noise_features` and the hc counts for
  existing columns. The crc32 collision test gains `errors`, `missing`,
  `duplicates` and the five block names; spawn children are not named.
- **Alternatives:** draws of length n_rec or `copy1` streams for copy
  defects (copies not nested across δ); an (n, k) matrix of uniforms; one
  stream per noise column (up to 204); a new root; `exposure/cancel`
  (dropped by D-128).
- **Rationale:** nesting is the coupling of `dependence_strength` (D-055),
  and spawned children need no registry entry.

## D-135 · 2026-12-16 · Corruption architecture, order, `Observed`, oracle safety

- **Decision** (spec §13.3):
  - step 13 after the clean `Dataset`: `corruption.observe(X, days,
    start_day, *, knobs, seed) -> Observed | None` (`insbench/corruption.py`,
    masks in `insbench/missingness.py`), given clean observables only;
    `None` iff the four rates are 0;
  - order on the n originals: errors → exposure artefacts → missing values;
    then duplicates copy the observed record. Masks and errors read clean
    values; a masked cell is NaN whatever its error, so `X.isna()` is the
    mask;
  - `Observed` is an internal frozen dataclass (`X`, `days`, `exposure`,
    `duplicated`, typed `statistics`); no per-cell matrix or log;
    `Task.__init__` gains the internal keyword `observed=None`, last,
    carried by `__reduce__` and `_restore_task`;
  - oracle safety (O1–O4): records are functions of (x_i, D_i, k_i, U_i), U
    is independent of the claim draws, the split is by policy, evaluation
    uses the clean e. Checked by an AST test (no import of `claims`,
    `severity`, `metrics`, `world`), a signature test and a structural test.
- **Alternatives:** corrupting per part at split time; duplicates first
  with their own draws; missing before errors; MAR on the recorded anchors
  (exact only at ρ = 0); a Monte Carlo oracle-safety test (vacuous).
- **Rationale:** freMTPL2's twins match in every observed field; reading
  clean values keeps each defect independent of the others' rates and
  nested; the lemma conditions of spec §11 hold by construction.

## D-136 · 2026-12-16 · Missing values

- **Decision** (spec §13.6): source blocks `licence`, `history` (kept,
  *(prov.)*), `vehicle`, `location` and one shared `auxiliary` block (every
  `aux_*`); present columns of a block are missing together; the anchors
  `driver_age` and `region`, and everything outside `X`, are never missing.
  π_ib = p·ψ_b(i), M_ib = 1[U_ib < π_ib]; ψ is 1 (MCAR), 1 + (r_age + r_reg +
  s_start)/3 (MAR given the clean anchors and the start day), or 1 +
  0.8·σ_b·r_b(own clean driver) (MNAR; 1 for `auxiliary`). The r are centred
  population mid-ranks from exact cached tables of the canonical population
  (covariate drift 0), so E[ψ] = 1 and each eligible column is missing with
  probability exactly p at ξ = 0; p ≤ 0.5 keeps π < 1. Dtypes as in D-126.
- **Alternatives:** (b) no `history` block; (c) independent cells without
  anchors; (d) noise never missing; one block per noise column (51 % of rows
  incomplete at p 0.05); a logistic tilt with a calibrated intercept (a root
  finder; prefix or `dgp_seed` dependence; clipping breaks the exact mean);
  MNAR on λ (a `dgp_seed` dependence); block multipliers (no source).
- **Rationale:** sources fail as a whole; the mid-rank tilt is exact in
  closed form, bounded, monotone and transform-invariant; clean drivers keep
  masks nested across rates and independent of `error_rate`.

## D-137 · 2026-12-16 · Input errors

- **Decision** (spec §13.4): a validated entry system. Cell (i, c) is
  selected iff u^sel < ρ, independently per eligible cell. Eligible:
  `driver_age`, `licence_years`, `bonus_malus`, `vehicle_age`,
  `vehicle_power`, `vehicle_brand`, `fuel`, `region`, `density`, and
  `vehicle_model`, `postcode` when present; never `area`, `aux_*` or fields
  outside `X`. Forms with equal shares *(prov.)*: last-digit substitution
  folded into `FEATURE_RANGE` (never a no-op, |v′ − v| ≤ 9); defaults
  `bonus_malus` 100 and `vehicle_age` 0 *(prov.)*; sentinel 99 for
  `driver_age` and `vehicle_age` (D-132); `density` ÷ 100 *(prov.)*; a wrong
  level (γ ± 1) mod L. Errors never write NaN, ±inf or a label outside the
  category list, nor change a dtype. Defaults equal to the clean value are
  counted as selected, not changed; side-effect inconsistencies are counted.
- **Alternatives:** (b) gross keying typos (transposed, doubled or dropped
  digits, mostly out of range; they dominate log-linear models, so the GLM's
  Score would measure input hygiene); (c) (a) plus gross typos at a fixed
  share; exactly one error per record; `area` recomputed from an erroneous
  `density`; errors in `aux_*`; malformed labels.
- **Rationale:** freMTPL2 shows no out-of-range bonus-malus or power values
  but spikes at 99/100; a stale `area` is a realistic, detectable cue; noise
  columns are excluded so that ρ's effect does not depend on
  `n_noise_features`.

## D-138 · 2026-12-16 · Exposure artefact forms

- **Decision** (spec §13.5): an artefact iff u^sel_i < ε, form
  min(1, ⌊2·u^form_i⌋) with equal shares *(prov.)*: `full_term` (D̃ = 365, a
  no-op at D = 365, no source) and `overlap` (D̃ = D + O, O = 1 + min(82,
  ⌊83·u^val_i⌋)). The start date never changes; copies inherit ẽ. The
  level-4 ε makes the expected share of ẽ > 1 equal freMTPL2's 0.181 %,
  computed exactly from the §4.5 law of D: ε* = 2 × 0.00181 / P_{>1}, with
  P_{>1} = Pr(D + O ≥ 366) = 0.2919872 at `full_year_share` 0.25
  (`scipy.special.betainc`), so ε* = 0.0123978 and the preset takes 0.0124.
  A test recomputes P_{>1}; the tuning rule never changes ε.
- **Alternatives:** the designs' `hundredths` and `two_terms`; `overlap`
  alone; matching the excess exposure mass as well (needs another form mix,
  spec §11); a simulated ε (sample noise).
- **Rationale:** `overlap`'s mean of 42 days (0.115 years) is close to
  freMTPL2's mean excess of 0.114 years (the model gives 0.1085 years at
  level 4); enlarge-only forms keep every claim inside the recorded period.

## D-139 · 2026-12-16 · Level-4 preset (provisional; tuned rates)

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): the level-4
preset with the tuned rates (`missing_rate` 0.10, `error_rate` 0.045) and
every other value of this entry are frozen for major 1 without a source
("frozen, no source" in `docs/calibration.md`); "provisional" in the title
now means "without a source", not "may change".

- **Decision** (spec §13.10): level 4 (`real_life`, since 0.4, available)
  is the level-3 preset plus `tail_prob` 0.05, `tail_alpha` 2.5,
  `covariate_drift` 0.5, `concept_drift` 0.25 (κζ = −0.03 a year with κ =
  −0.12, D-125), `inflation` 0.03, `missing_rate` 0.03, `missing_mechanism`
  "MNAR", `error_rate` 0.01, `duplicate_rate` 0.01, `exposure_error_rate`
  0.0124 (D-138); no cancellations (D-128). Every value is *(prov.)* (D-132).
  `missing_rate` and `error_rate` are the start of the tuning rule (D-140),
  so the preset is provisional until the tuning run; its tuned values
  ("tuned values: D-139") are recorded in this entry then, with
  `_LEVEL_4_KNOBS` and the table of §13.10. The level-4 goldens are written
  after the tuning (D-143).
- **Tuned values** (2026-12-16, the rule of D-140 on the tuning worlds):
  `missing_rate` 0.10 and `error_rate` 0.045 (candidate 7, the first
  confirmed; `missing_rate` is at its cap). Every other value above is
  unchanged, and every value stays *(prov.)*. At this preset 9.9 % of the
  eligible cells and 40.5 % of the records have a missing value (`dgp_seed`
  0, `seed` 0, 200 000 policies). `_LEVEL_4_KNOBS` and the table of §13.10
  hold these values; the numbers of the run are in D-140 and in the
  "Tuning result" of spec §13.10.
- **Alternatives:** the v0.3 stress drift (κζ = −0.12 a year, ζ = 1: a
  stress test, not real life); the designs' rates (missing 0.05 MNAR or
  0.03 MAR, errors 0.01 per record, duplicates 0.03, ε 0.005); cancellations
  at ω 0.15; `tail_alpha` ≤ 2 (unstable severity Scores).
- **Rationale:** one table owned by the lead; every structure of levels 1–3
  and of the time axis at a moderate size; `duplicate_rate` below freMTPL2's
  bound of 0.0137; MNAR is the harder and more realistic mechanism.

## D-140 · 2026-12-16 · Level-4 tuning rule

Confirmed by the owner's freeze decision of 2026-12-17 (D-177): the result
of this rule (candidate 7) is frozen for major 1, and the D-107 reading of
its noise protocol (`dgp_seed` 0, `seed` 1–20) is confirmed. The small
margin of `GammaGLM` (4.02 against 4) and `missing_rate` at its cap,
reported with v0.4, are kept as measured.

- **Decision** (spec §13.10), fixed before any run: worlds `dgp_seed` 0–99,
  `seed` 0, and for the noise `dgp_seed` 0 with `seed` 1–20 (the D-107
  reading). Candidates j = 0..8, only ever raised: `missing_rate`
  min(0.03 + 0.01j, 0.10) and `error_rate` min(0.01 + 0.005j, 0.05), as
  decimal literals. (1) Screen all 100 worlds (200 000 policies, no fit
  beyond `Null`): L4.3 (a)–(d), and every realised defect share within ±20 %
  *(prov.)* of its expectation. (2) Confirm on worlds 0–19: Score_clean −
  Score_obs ≥ 4·sd_m for every L4.2 model in every world (sd_m with ddof 1
  over the 20 noise seeds, per candidate), and L4.1. (3) Otherwise the next
  candidate; if candidate 8 fails, ask the owner, never relax the criterion.
  (4) Record the rates, screen minima, sd_m, smallest ratios, warnings and
  runtime in D-139 and D-140. The level-4 values stay provisional until this
  run; it runs as a resumable background job (about 480 fits a candidate).
- **Alternatives:** the 2-sd rule of the level-4 design (a joint pass
  probability of 0.52–0.94); an observed additive ceiling in the screen
  (dropped, spec §11); lowering a rate; tuning `duplicate_rate` or ε.
- **Rationale:** with 19 degrees of freedom 4 estimated sds are at least 2.92
  true sds with 95 % probability, so each model passes 18 of 20 with
  probability 0.99999 (jointly 0.99996); D-107 precedent; raising only keeps
  the defects nested and the search monotone. Steps and caps are *(prov.)*.
- **Result** (run of 2026-12-16, `benchmarks/level4_tuning.py`, tuning
  worlds only; the full table is the "Tuning result" of spec §13.10):
  - Screen: candidates 0–7 each pass in 100 of 100 worlds. L4.3 minima,
    the same for every candidate: (a) 0.1640, (b) 0.2524, (c) 0.0086, (d) on
    everywhere. The realised shares of candidate 7 are within 3.3 % of their
    rates. They do not vary between the worlds (the clean portfolio and the
    defect draws depend on `seed` only), so the ±20 % check is one draw per
    candidate.
  - Confirmation: candidates 0–6 fail only through `GammaGLM` (smallest
    ΔS/sd 2.27, 2.60, 3.21, 3.15, 3.71, 3.89, 3.97) and, for candidates 0
    and 1, `LightGBMTweedie` (3.06, 3.72). Candidate 7 (0.10, 0.045) is
    confirmed. Its smallest ΔS/sd_m (sd_m in brackets): `LightGBMPoisson`
    7.25 (0.0082), `PoissonGLMM` 24.57 (0.0039), `PoissonGLM` without hc
    24.45 (0.0033), `PoissonGAM` without hc 10.32 (0.0036), `GammaGLM` 4.02
    (0.0142), `LightGBMTweedie` 7.37 (0.0100). L4.1 holds in 20 of 20
    worlds for every candidate. The only warnings are the expected D-045
    warnings of the flat `PoissonGLM` and `PoissonGAM` (40 each per
    candidate).
  - Runtime: 2 h 4 min for candidates 0–7 on one 10-core laptop (screens
    about 1 min with 4 processes, confirmations 10–17 min with 2). The
    largest peak RSS of a process is 5.4 GB.
  - The margin of `GammaGLM` is small (4.02 against 4) and `missing_rate`
    is at its cap. Both are reported to the owner with the stage.

## D-141 · 2026-12-16 · Baseline defect rules

- **Decision** (spec §13.9), in the internal module
  `insbench/baselines/_defects.py`, at `fit` and `predict`:
  1. a value of a `NUMERIC_FEATURES` column outside `FEATURE_RANGE` is
     missing (clean data never trigger it, also under covariate drift);
  2. imputation learned on the training rows: the lower median of the valid
     values; for `vehicle_brand`, `fuel` and `region` the mode by
     `math.fsum` of min(ẽ, 1), the smallest code on ties;
  3. a missing hc value takes its parent's effect (a zero block in the flat
     design, b = 0 in `PoissonGLMM`);
  4. regressions only: indicators `missing[<col>]` from NaN (not from
     invalid values), merged on exact equality, kept only with ≥ 1 training
     claim, appended after the v0.3 fixed design;
  5. min(ẽ, 1) in offsets, weights, `init_score`, mode weights and `Null`;
  6. unknown labels raise; `portfolio.category_codes` is never relaxed;
  7. no warnings. `coefficient_recovery` refuses any defect knob > 0.
- **Alternatives:** relaxing `category_codes`; unmerged or unsupported
  indicators, or indicators for invalid values (collinear or separated
  columns); a mean or upper median; a predict-only warning; complete cases,
  mean imputation without indicators, MICE (a stream, slow).
- **Rationale:** the rules touch defective cells only, so v0.3 results stay
  bit-identical; the lower median is a value the column takes; the suite
  turns warnings into errors and every level-4 task has defects.

## D-142 · 2026-12-16 · Card, command line and `truth` under defects

Amended by D-217 (2026-12-22): card schema 5 was removed before `1.0.0rc1`; the
card has schema 4 (D-226).

Amends D-060 (schema 4).

Amended by D-178 (2026-12-17): card schema 5 adds the knob
`world_structure` to `knobs`; `Card.from_dict` and `Card.from_json` read a
schema-4 card and upgrade it, and only schemas 1–3 stay refused.

- **Decision** (spec §13.11, §13.8):
  - Schema 4; schemas 1–3 refused. 29 `knobs`; `feature_dag` (the clean
    DAG) and the keys of `world` unchanged. New keyword-only last field
    `Card.corruption: dict | None = None` (`to_dict` places it after
    `world`), `None` iff every defect knob is 0; sub-blocks `order`, `errors`, `exposure`,
    `missing` (with `dtypes`, the schema for `read_csv`), `duplicates`,
    `evaluation`. `achieved` gains a last key `observed` (`n_rows`,
    `n_copies`, `missing`, `errors`, `exposure`, `recorded_frequency`);
    the other keys stay clean statistics.
  - CLI on a defect task: `policies` = observed records, `claims` = the v0.3
    table, `truth` = `task.truth(task.data)`, `policies_clean` =
    `clean_data(task.data)` (only when a defect knob is positive; added to
    `TABLES`). CSV writes the four float64 integer columns as integers,
    empty for NaN.
  - `truth(on)`: one row per row of `on`, the record's id, its policy's
    clean values; v0.3's table bit for bit without defects.
- **Alternatives:** a positional `corruption` after `world`; a
  `defects.<ext>` log; `truth` per policy or with `original_id`; writing
  every integer-valued float as integer (changes an all-1.0 exposure).
- **Rationale:** keeps positional construction and v0.3 files byte-identical
  without defects; comparing the two policies tables gives every defect.

## D-143 · 2026-12-16 · Tests and golden snapshots of v0.4

- **Decision** (spec §13.12, §13.11, §13.3):
  - fast suite: A1 (every golden byte-identical, `rng_raw_streams.json`
    included; a stream spy; the property test with the defect knobs at 0;
    v0.3 baseline results); a property test with the defect knobs on
    (levels 0–4); prefix stability and nesting per defect; forms
    (substitution exhaustively); masks; rates within 4 SE; the grouped
    split; `Oracle` = 1 and `evaluate(test) == evaluate(clean_data(test))`;
    the AST, signature and structural oracle-safety tests;
  - goldens, additions only (D-077), in
    `tests/golden/test_golden_corruption.py` (`dgp_seed` 0, `seed` 0, 5 000
    policies): `missing_l3_{mcar,mar,mnar}`, `errors_l3`, `duplicates_l2`,
    `exposure_l2`; after the tuning `world_l4_d{0,1,2}`,
    `severity_l4_d{0,1,2}` and `corruption_l4_d{0,1,2}` through
    `LEVELS_V04 = (4,)`;
  - `tests/test_acceptance_v04.py`, marked `slow` and `v04_acceptance`, runs
    only with `--runslow --runv04`; a nightly job `v04` once the tuned preset
    is recorded; `FUTURE_KNOBS` tested by monkeypatch; the NaN-raises tests
    rewritten (D-127).
- **Alternatives:** the designs' Monte Carlo oracle-safety test (vacuous);
  mechanism goldens per level (they do not depend on `dgp_seed`); the v0.4
  acceptance under `--runslow` alone (would score 3000–3019 routinely).
- **Rationale:** D-077, the D-124 gate pattern, and honest tests on fresh
  worlds (invariant 9).

## D-144 · 2026-12-16 · Knobs, constants and level 4 in `config`

- **Decision:**
  - `COPY_ID_OFFSET` ($10^9$) and `DEFECT_KNOBS` (the four rates, in knob
    order) are public constants of `insbench.config`, in `config.__all__`
    but not in `insbench.__all__`. `insbench.corruption` imports and
    re-exports both, so the path `insbench.corruption.COPY_ID_OFFSET` that
    §13.7 documents works as well. `task.py`, `card.py`,
    `baselines/recovery.py` and the benchmarks import them from `config`; a
    first `recovery.py` kept its own tuple `_DEFECT_KNOBS`, and a first
    `generation.py` its own literal.
  - The ranges of the four rates are a fourth table,
    `config._V04_INTERVALS`, checked as the fifth step of `resolve_knobs`;
    `missingness.MAX_MISSING_RATE` is read from it (a first version had a
    second literal 0.5).
  - One private helper, `_as_choice(name, value, choices, *, upper)`,
    validates both string knobs: `severity_family` (lower case for the
    hint, as before) and `missing_mechanism` (upper case, §13.1). Two
    choices are joined as "'A' or 'B'", so the `severity_family` messages
    are unchanged.
  - The copy-id bound of §13.1 is a public validator,
    `config.check_copy_ids(n_policies, knobs)`, next to `check_n_policies`.
    `make_task` and the pre-validation of `insbench generate` call it, so
    the bound has one message and the command line reports it with exit
    status 2 before it looks at DIR. The first command line left the check
    to `make_task`, so a DIR that already held files gave the output error
    (exit status 1) instead.
  - `FUTURE_KNOBS` is an empty `MappingProxyType`. The tests patch it with
    `{"cancellation_rate": "0.9"}`, a name that cannot clash with a knob,
    and patch level 4 out (`_without_level_4`) to test the "future level"
    path; a first test rewrote the source line of `_AVAILABLE_LEVELS`
    instead, which any reformatting would break.
- **Alternatives:** the constants defined in `corruption.py` (the baselines
  would import the observation layer to read `DEFECT_KNOBS`) or twice; a
  copy of the old `_as_family`; the bound check duplicated in `cli.py`, or a
  private helper of `task.py`; `MAX_MISSING_RATE` as a public `config`
  constant; removing `FUTURE_KNOBS`.
- **Rationale:** `config` imports nothing from insbench, so every module can
  import these names without a cycle, and each value has one source.
  `check_copy_ids` is an addition to the module API of `insbench.config`,
  not to the package's top level.

## D-145 · 2026-12-16 · Missing values in code

- **Decision:**
  - `insbench/missingness.py` imports the parameters of the canonical
    population from the private names of `insbench.portfolio`
    (`_AGE_BETA`, `_bonus_malus_table`, `_region_probability` and others)
    instead of copying them, as `timeline.py` and `geography.py` must:
    `portfolio` does not import `missingness`, so there is no cycle.
    `tests/test_missingness.py` compares the tables with the independent
    `population()` of `tests/test_portfolio.py` (regions permuted to the MAR
    order): pmfs and mid-ranks are bit-identical, except the bonus-malus
    pmf, within 1.5e-16 relative, whose mid-ranks are identical.
  - `scipy.stats` (for `poisson.pmf`, which §13.6 names) is imported inside
    the cached builder of the bonus-malus table, with `scipy.special.pdtrc`
    for the last class; a module-level import would add about 0.1 s to
    `import insbench`.
  - ψ is evaluated as written, left to right: MAR as `1.0 + (r_age + r_reg +
    s_start) / 3.0` (a division, not a product with 1/3), MNAR as `1.0 +
    0.8 * σ_b * r`; MCAR compares $U < p$ with the scalar $p$. The golden
    files pin these bits.
  - At `missing_rate` 0, `missing_masks` returns an empty dict, after it has
    validated every input, and creates no stream. `apply_missing` requires
    exactly the present blocks of `X` when the rate is positive and an empty
    mapping at 0; the rate alone decides the dtypes, never the realised
    masks.
  - Inputs are checked before any stream: all ten base features, no column
    outside the anchors and the blocks, and the driver values on their exact
    supports when a mechanism reads them. A column is in the `auxiliary`
    block iff its name fully matches `aux_[0-9]{2,}`, the names of
    `portfolio.noise_columns`, so a misspelt `aux_1` is refused.
  - Masks and population arrays are read-only. `missing_probabilities`,
    `population_table`, `missing_blocks`, `eligible_columns` and
    `missing_dtypes` are public names of the internal module, used by
    `observe`, the card and the tests.
  - The rate test of §13.12 (200 000 policies, three mechanisms, $d \in
    \{0, 0.5, 1\}$) runs in the fast suite, in about 3.5 s.
- **Spec amended:** §13.6 stated $\sum_{k=0}^{1825} s_\text{start}(k) =
  0$ exactly; that holds in exact arithmetic, while the `math.fsum` of the
  float64 values is −2.2e-16, and the test asserts |fsum| < 1e-15, the
  tolerance §13.6 gives for the tables. §13.6 now says "in exact
  arithmetic" and gives the fsum and the bound.
- **Deviation from the spec:** the messages of the module's functions name
  their arguments (`rate`, `mechanism`), not the knobs; `resolve_knobs` has
  already checked the knobs with the messages of §13.1.
- **Measured** (development machine): at 1 000 000 policies the masks take
  0.013 s (MCAR), 0.155 s (MAR) and 0.018 s (MNAR), and `apply_missing`
  about 0.007 s. With `seed` 0, at 200 000 policies and $p$ = 0.1, the MCAR
  share of the `location` block is +3.25 standard errors from $p$, inside
  the 4-SE bound of the rate tests; the stream is the one `observe` uses.
- **Alternatives:** copies of the constants (two sources); a module-level
  `scipy.stats` import, or the closed form `exp(xlogy − gammaln − μ)`
  (bit-identical in scipy 1.18, but not the function §13.6 names); a
  product with 1/3; all-False masks or `None` at rate 0; accepting any
  subset of blocks, or inferring the dtypes from the masks; checking only
  the columns a mechanism reads, or clipping values outside the support; a
  `startswith("aux_")` test.
- **Rationale:** one source for the population, a fast `import insbench`,
  and dtypes that are a function of the knobs (§13.6). Whether an `X` is
  valid should not depend on the mechanism, and a value outside the support
  would leave ψ undefined, which is an integration bug.

## D-146 · 2026-12-16 · Observation layer in code

- **Decision** (`insbench/corruption.py`):
  - `observe` validates every input before any stream and before it decides
    that there is nothing to do: `knobs` is a `Knobs`, the seed, all base
    features and only known columns, no missing value, the five integer
    columns exactly int64 and inside `FEATURE_RANGE` (bonus-malus on a level
    of its scale), the clean categories and `ordered` flags (the hc columns
    against the catalogue and the geometry labels), density in [1, 30 000],
    finite `aux_*` columns, days 1–365 and start days 0–1825. No stream is
    created for an invalid input, and a call without defects still pays for
    the checks (about 0.05–0.1 s per 500 000 policies; `make_task` skips the
    call, D-149). The observed integer columns keep the clean int64 dtype
    when errors are written.
  - Each error stream and the exposure stream spawn their three children
    and draw `random(n)` from them in the order select, form, value (the
    children are independent streams, so the order cannot change a value).
    An error column is replaced in the shallow copy only when at least one
    selected cell changed; at `missing_rate` > 0 `apply_missing` replaces
    the integer columns anyway (float64).
  - `Observed.statistics` is an `ObservedStatistics` of nested frozen
    dataclasses (`MissingCounts`, `ErrorCounts`, `ExposureCounts`) that hold
    Python ints and plain dicts, a sub-block `None` when its knob is 0.
    `MissingCounts` keeps numerators and the denominator (`cells`,
    `eligible_cells`, `rows`, `by_column`); shares are computed only by
    `ObservedStatistics.to_dict(n_claims=...)`, which emits the
    `achieved["observed"]` block of §13.11 in its key order. Plain dicts,
    because a `MappingProxyType` cannot be pickled and `Task.__reduce__`
    carries `Observed`. The dataclasses compare by value; `hash()` of them
    raises `TypeError`, and nothing hashes them.
  - No-ops: `selected_cells` and `selected_artefacts` count the selections;
    `changed_cells` is counted from the form of each changed cell after the
    masks (a changed cell that is later missing drops out), and `full_term`
    only where the recorded days differ from $D$.
  - The forms are public functions of the uniforms (`form_index`,
    `substitute_digit`, `shift_level`, `overlap_days`, `recorded_days`), so
    the form tests of §13.12 run on hand-built inputs, and the exposure
    golden test recomputes the forms with `recorded_days` itself (D-153).
  - `record_layout(duplicated)` returns the record positions and ids (each
    copy right after its original, id `COPY_ID_OFFSET` + $i$) and refuses
    copies when $n \ge 10^9$; `Task` builds its records with it.
    `has_defects(knobs)` (a knob of `DEFECT_KNOBS` positive) is public too;
    `task.py` and the command line branch on it.
- **Spec amended:** `ObservedStatistics` also carries
  `recorded_total_exposure` at its top level, always computed, because
  `recorded_frequency` needs it when only duplicates are on; `to_dict`
  places it inside the `exposure` block only when that block exists, as
  §13.11 lays out. The `Observed` table of §13.3 did not name it; it now
  does.
- **Deviation from the spec:** the postcode labels and a postcode's region
  (for `postcode_outside_region`) come from the cached
  `geography.geometry(n)`, not from `postcode_table(n)` as §13.4 words it;
  the values are the same (a test compares `geometry(2000).region` with the
  codes of `postcode_table(2000)["region"]`), and `postcode_table` builds a
  new frame on every call.
- **Measured:** `observe` on 1 000 000 level-4 policies at the provisional
  preset of D-139 took 0.32 s (review probe).
- **Alternatives:** returning `None` before validating, or validating only
  what each enabled step reads; accepting any integer dtype;
  `MappingProxyType` fields or (name, count) tuples; shares stored as
  floats; private form functions; replacing every column with a selected
  cell; leaving the record layout to `Task`.
- **Rationale:** the codebase validates before it draws, and no stream is
  created for an input that is refused (D-024); integer counts are exact
  and comparable across prefixes; one tested rule for ids and order keeps
  `Task`, `split` and the goldens consistent.

## D-147 · 2026-12-16 · Regression baselines under defects in code

- **Decision:**
  - The rules live in `insbench/baselines/_defects.py`, which imports only
    `_base` and `portfolio` (no statsmodels, no `_regression`), so
    `lgbm.py`, `glmm.py` and `_highcard.py` use it without an import cycle.
    `DefectDesign`, the wrapper around every v0.3 design (it imputes, then
    appends the kept indicators after the fixed design and before the hc
    blocks), subclasses `Design` in `_regression.py`. `EXPOSURE_CAP` and
    `capped_exposure` are defined in `_base` (used by `training_arrays` and
    `Null`) and re-exported by `_defects`, which imports `_base`.
  - On data without defects `DefectRules.impute(X)` returns the same `X`
    object and no indicator exists, so every v0.3 path runs on identical
    inputs. The fitted `DefectRules.imputed` is a plain `dict` (a
    `MappingProxyType` made fitted models unpicklable); fitted models with
    defects pickle and predict identically.
  - Indicators are merged as §13.9 prescribes (groups keyed by the
    `numpy.packbits` bytes, then `numpy.array_equal`); at `predict` only the
    NaN mask of the named column is read.
  - Flat design (`PoissonGLM`, `PoissonGAM` on the sparse engine): blocks
    and references are learned on the rows with an observed level; a
    missing row enters the engine with the code of the first reference
    level, whose block row is zero, and at `predict` the code −1 reads an
    appended zero effect. `HighCardinalityColumn.codes` gained a keyword
    `missing=False`; the flat design and `PoissonGLMM` pass `missing=True`,
    every other caller stays strict. `_sparse.py` is unchanged.
  - A user's extra column named like a kept indicator (`missing[bonus_malus]`
    next to NaN in `bonus_malus`) makes `PoissonGLM` and `GammaGLM` raise the
    existing "whose names are taken by the design" `ValueError`.
    `PoissonGAM` fits: it names an extra column's spline columns
    `<name>[s<k>]`, so no name clashes, and both names are in its `params`.
  - Rewritten v0.3 tests besides those that pinned `ValueError` on NaN:
    `test_gam_is_constant_beyond_the_boundary_knots` probed with
    `driver_age` 200, now outside `FEATURE_RANGE` and imputed, so it probes
    with 90, beyond the upper boundary knot (the property and its threshold
    are unchanged); the `density` 0.0 case of
    `test_regressions_reject_unusable_features` now asserts the prediction
    at the imputed value; the "prefix of the labels" case of
    `tests/test_baselines_hc.py` became a test of its own, since a prefix
    gives missing hc values, which now fit.
- **Open:** an hc column that is missing on every training row and has
  claims gets an all-ones indicator, collinear with the intercept, and the
  flat engine reports a singular design. §13.9 does not cover it; it is
  unlikely at any rate on offer.
- **Alternatives:** `DefectDesign` in `_defects.py`; a "missing" level per hc
  column, or a change of `_sparse.py`; relaxing `codes` for every caller;
  comparing all pairs of masks, or reading the union of the merged masks at
  `predict`; public fitted attributes; making `PoissonGAM` raise although no
  name clashes.
- **Rationale:** a zero block row is exactly the parent's effect under the
  reference coding (D-099), so the engine needed no change; the import graph
  stays acyclic; no v0.3 input changes, which the snapshots of D-148 check.

## D-148 · 2026-12-16 · `PoissonGLMM` and LightGBM under defects; v0.3 results pinned

- **Decision:**
  - `PoissonGLMM`: the fixed part is `DefectDesign(_LinearDesign(...),
    learn_rules(...))` with the rules of `PoissonGLM`, the hc columns
    included, so `vehicle_model` and `postcode` join the indicator of their
    block as in the flat `PoissonGLM`. For $b = 0$ at a missing level: when a
    training code is −1, the penalised block gains one more label,
    `"<missing>"`, declared a reference (no column), and the missing rows get
    its code; width, column names, penalty and effects are those of v0.3,
    and `random_effects` has no `"<missing>"` key. Without a missing training
    value the v0.3 block is returned unchanged. At `predict` the code −1
    reads an appended 0.
  - `learn_rules` runs before `learn_columns` in `PoissonGLMM.fit`, so on
    data with several faults at once (a bad `fuel` label and an hc column
    that is not categorical) the label `ValueError` now comes before the hc
    `TypeError`; data with one fault behave as before.
  - LightGBM: rule 1 applies to the six `FEATURE_RANGE` features (an
    out-of-range value, ±inf included, becomes NaN); `vehicle_brand`,
    `fuel`, `region` and `area` go through `_codes_or_nan`, built on
    `_defects.category_codes_or_missing`, so the unknown-label message is
    v0.3's. `LightGBMTweedie` computes `capped_exposure` once per fit and
    uses it for the label, the weight, the unit $c$, `init_score` and the
    base rate; `LightGBMPoisson` gets it from `training_arrays`.
  - "v0.3 results, bit for bit" is pinned against a real v0.3 run, not one
    rebuilt from helpers that v0.4 changed: `tests/test_baselines_defects.py`
    and `tests/test_baselines_defects_lgbm_glmm.py` store per model the
    `math.fsum` of the test predictions and the first two predictions of the
    code of commit cf76bb0 (a `git archive` copy), compared at rtol 1e-9,
    atol 0: `Null` (three targets), `PoissonGLM`, `PoissonGAM` and `GammaGLM`
    on a level-2 task, the flat `PoissonGLM` on a level-3 task, and
    `LightGBMPoisson`, `LightGBMTweedie` and `PoissonGLMM` on a level-3 task
    with hc columns. On the machine that wrote them the current code gives
    them bit for bit. Other tests compare the LightGBM input matrices with
    the v0.3 encoding, rebuilt in the test, exactly.
- **Spec amended:** §13.9 rule 1 said that in an extra numeric column
  (`aux_*`, a user's column) "±inf still raises `ValueError`, as in v0.3".
  That holds for the regressions and `PoissonGLMM`. LightGBM never raised
  there, in v0.3 or now: `_Encoder.matrix` reads an extra numeric column
  with `to_numpy(float64, na_value=nan)`, so NaN is native and ±inf goes to
  the booster, which trains and predicts with it (LightGBM 4.7). A test
  pins this. Raising would be a change of v0.3 behaviour that the
  "Contracts that change" of §13.9 do not list (one line in
  `_Encoder.matrix`). §13.9 rule 1 and its LightGBM bullet now say that
  ±inf raises in the regressions only and that LightGBM reads such a column
  as it is.
- **Alternatives:** a change of `_sparse.py`; imputing hc levels by a mode,
  or dropping their rows; a penalised "missing" level with its own effect;
  the extra level at every fit; no indicators for hc columns in the GLMM;
  `observed_numeric` for every numeric column of LightGBM (the literal
  rule 1); the v0.3 snapshot as a golden file (a new golden module and
  `--update-golden`), or at byte equality (fragile across BLAS, platforms
  and LightGBM builds).
- **Rationale:** a reference level is a level without a column in the
  engine's existing contract. rtol 1e-9 lies far above the convergence
  noise (about 1e-12 relative) and the platform noise (about 1e-13), and far
  below the effect of any rule that fired on clean data.

## D-149 · 2026-12-16 · Step 13 in `make_task`: `observe` only on defect tasks

- **Decision:** `make_task` runs `observe(joined, days, start_day,
  knobs=knobs, seed=sample_seed) if has_defects(knobs) else None`, with
  `joined` the clean `X` after any drift transport with the hc and noise
  columns joined, `days = days_at_risk(exposure)` (int64) and `start_day`
  the start days. The copy-id bound (`check_copy_ids`, D-144) comes right
  after `resolve_knobs`, `check_n_policies` and the two seed checks, before
  any stream.
- **Spec amended:** the step-13 snippet of §13.3 called `observe` on every
  task. The outputs are identical either way (at zero rates it returns
  `None` and creates no stream; the stream spy and the A1 tests hold for
  both), but the unconditional call costs its input checks (D-146) on the
  generator's own clean output on every task of levels 0–3: 0.12 s per
  1 000 000 policies, measured at level 3, about 8 % of the generation.
  The snippet now shows the conditional call and gives the 0.12 s cost.
  Calling it unconditionally is a one-line change.
- **Measured** (macOS, one process, `dgp_seed` 0, `seed` 0, 1 000 000
  policies, at the provisional preset of D-139, before the tuning): level 4
  `make_task` 2.65 s (two runs: 2.65 and 2.66 s), of which `observe`
  0.32 s; `task.data` 0.05 s; `split()` 0.12 s; peak RSS 1.16 GB with
  `task.data` and the split included; 1 010 037 records. Level 3, the same
  call: 1.62 s and 0.77 GB. `benchmarks/generation.py --levels 3 4` on a
  machine loaded by other agents: level 4 2.65 s and 1 171 MB (`observe`
  0.31 s), level 3 1.61 s and 731 MB. Both levels are within the budget of
  10 s and 2 GB.
- **Alternatives:** the unconditional call of the snippet.
- **Rationale:** A1 holds by construction either way, and skipping the call
  keeps the generation of levels 0–3 at its v0.3 cost.

## D-150 · 2026-12-16 · `Task` with observed records

Confirmed by D-176 (2026-12-17): pickles across insbench versions, and
across pandas major versions, are outside the stability contract of major
1 (spec §14.11.6); a pickle is supported within one environment only. A
`Task` with a keyed sample seed (D-160) pickles with its `KeyedSeed`.

- **Decision:**
  - `Task.__init__` raises `ValueError` ("observed must be given iff a
    defect knob (missing_rate, error_rate, duplicate_rate,
    exposure_error_rate) is positive") when `observed` is given on a task
    without defects or missing on a defect task, so a task with defect knobs
    never hands out clean data, nor the reverse.
  - The constructor keeps read-only copies of `observed.days`, `exposure`
    and `duplicated` (unpickled arrays are writable), keeps `X` and
    `statistics` as given, and, besides the checks of §13.8, checks that
    `statistics` is an `ObservedStatistics` with `n_rows` = $n$ +
    `n_copies` and `n_copies` = the number of duplicated policies, which
    the `repr` line and the card read.
  - The record layout is computed once with `corruption.record_layout` and
    stored read-only in two slots, `_record_position` and `_record_id` (16
    bytes per record). A training part is the records whose policy is not a
    test policy, a test part the records of test policies with an id ≤ $n$;
    so every part is a subsequence of `task.data`.
  - `evaluate`, `evaluate_severity`, `evaluate_pure_premium` and `ceilings`
    read the clean $e[P]$ and $N[P]$ on every task (for `claim_policy` and
    `total_amount` too), with no branch for tasks without defects: there the
    identity rule guarantees `on.exposure` = $e[P]$ and `on.claim_count` =
    $N[P]$ exactly, so the reports are those of v0.3, bit for bit.
  - Identity-rule messages on defect tasks say "records". An unknown id:
    "the dataset does not belong to this task: k of its m records are
    unknown (first at index j: policy_id …; the task has the policies 1 to
    n and c copy records, policy_id 1000000000 + i for a policy i with a
    copy)". A changed count ends with "; a copy record has claim_count 0"
    when the first offending row is a copy. An id is a copy iff it exceeds
    `COPY_ID_OFFSET`, the difference is in $1..n$ and that policy has a
    copy; the subtraction is made only above the offset, so no int64 value
    wraps around, and ids such as ±2⁶³ are refused as unknown (tested).
  - The `repr` line prints all five counts of §13.8, zeros included.
  - `clean_data` of an empty dataset returns an empty `Dataset` with the
    clean columns, as `truth` accepts an empty dataset; `evaluate` still
    refuses one.
  - `Task.data` of a defect task builds `X` with `take()`, a full copy
    (about 0.05 s and 130 MB at 1 000 000 policies), not the lazy
    copy-on-write copy that tasks without defects get under pandas 3; the
    docstring says so.
  - Pickles: `_restore_task` takes `observed` last, default `None`, but a
    task pickled by v0.3 does not load under v0.4, because its `World` and
    `Knobs` lack the five new knobs (`ValueError` from `Knobs`, checked with
    a v0.3 tree). The spec promises no cross-version pickles and none are
    offered. The first version claimed that v0.3 pickles still load; its
    test is now `test_restore_task_takes_observed_last_and_optional` and
    says that it checks the signature only.
- **Alternatives:** accepting any combination of `observed` and knobs;
  keeping the given arrays; computing the layout per call or per part; a
  branch that reads `on.exposure` on tasks without defects; the v0.3 wording
  "policies"; leaving out the counts of defects that are off; raising on an
  empty dataset; defaults for the v0.4 knobs in the restore path of `World`
  and `Knobs` (loading v0.3 pickles).
- **Rationale:** every constructor array is already a read-only copy; one
  layout is the single source of record order and copy ids; one evaluation
  path is simpler and is what §13.8 asks; `clean_data` is a data accessor,
  not a metric.

## D-151 · 2026-12-16 · Card schema 4 in code

- **Decision:**
  - The `corruption` block is built by a private helper of `task.py`,
    `_corruption_description(knobs, columns)`, from the constants of
    `corruption` and `missingness` (the MAR weight from the private
    `missingness._MAR_TERMS`); `card.py` stays a generic, validated
    container. The helper could move to `corruption.py` as a public
    `describe` without changing any output.
  - Encodings §13.11 leaves open: `errors.streams` is a mapping column →
    `corruption/errors/<column>`; `mar_terms` is a list of {`variable`,
    `order`, `weight`}, where `order` is the direction in which ψ rises
    (`driver_age` "ascending", `region` the list `MAR_REGION_ORDER`,
    `start_day` "descending") and `weight` the float 1/3. The `definition`
    of `exposure` is the spec's text word for word; those of `errors` and
    `missing` are one ASCII paragraph each on the rules of §13.4 and §13.6.
  - `__post_init__` copies `corruption` into plain JSON values, so the
    strict-JSON checks apply to it, and checks it against `knobs` only: a
    defect knob is on iff its value is an `int` or `float` (not `bool`)
    above 0, and a knob absent from a hand-made `knobs` counts as 0.
    `achieved["observed"]` is not cross-checked.
  - `from_dict` checks `schema_version` before the key check, so a real
    schema-3 card, which has no `corruption` key, gets the regenerate
    message instead of "missing keys: corruption"; a dict without a version
    is still "not a card (missing keys: schema_version)" (D-060).
  - The key order of `to_dict` is computed from `dataclasses.fields` with
    `corruption` moved after `world` (a first version hard-coded the tuple).
  - `__str__`: a `corruption:` section after the knobs, one line
    `<block>: rate = <rate>` per non-`None` block, and no section when
    `corruption` is `None`; `observed:` as a heading with one indented line
    per key, a nested mapping on one line (`key: k = v, k2 = {a: 1, ...}`);
    `observed = n/a` without defects, the existing rendering of `None`.
  - `tests/test_level3.py::test_card_schema_3_at_level_3` is renamed
    `test_card_at_level_3` and asserts schema 4.
- **Spec amended:** `corruption["errors"]["density_divisor"]` is the float
  100.0, the constant the code divides by, so a reader of the JSON sees
  100.0; §13.11 wrote 100 and now names the float 100.0.
- **Alternatives:** a public `corruption.describe`, or the block built in
  `card.py`; `streams` as a list in column order; the weight as the text
  "1/3"; the int 100; the key check first (a schema-3 card refused for its
  missing `corruption`); a hard-coded key tuple; printing the mechanism and
  `evaluation` too, or "corruption: none"; leaving out `observed` at the
  defaults.
- **Rationale:** the block describes the observation model from its
  constants, so it is built next to them; §13.11 requires the regenerate
  message for schemas 1–3; existing tests build cards with arbitrary
  `calibration`, so only the check that §13.11 asks for is made.

## D-152 · 2026-12-16 · Command line under defects

- **Decision:**
  - `policies_clean.<ext>` is a target only when `has_defects(knobs)`, so
    the existing-file check and the rollback of a failed run of §10.9 cover
    it.
  - The CSV rule of §13.11 converts at write time only `policies.<ext>`,
    only in CSV and only when `missing_rate` > 0:
    `frame.astype({c: "Int64" for c in missingness.INTEGER_COLUMNS})`,
    which also fails loudly on a value that is not an integer.
    `policies_clean`, `claims` and `truth` never need it; Parquet writes the
    frame as it is.
  - The stale-file warning stays one line (D-120): first the tables of the
    other format (`TABLES` order, then postcodes), then this format's
    `policies_clean.<ext>` after a run without defects, then this format's
    `postcodes.<ext>` when the run wrote none. Nothing is deleted.
  - The summary line counts records on a defect task ("(N records, M
    claims)", N = `len(task.data)`, copies included) and keeps "(N policies,
    M claims)" otherwise.
  - The copy-id bound is part of the pre-validation (`check_copy_ids`,
    D-144), so it exits with status 2 before DIR is checked.
- **Measured:** at the defaults, levels 0–3, CSV and Parquet, 3 000
  policies: every data file (policies, claims, truth, postcodes) is
  byte-identical to the one the v0.3 command line writes (a `git archive`
  copy); `card.json` differs only in `schema_version`, the five knob keys in
  `knobs` and `world["knobs"]`, `corruption` null and `achieved["observed"]`
  null. That comparison was made once, outside the repository; the test
  formerly named `test_files_at_the_defaults_are_those_of_v0_3` compares the
  files with the task's frames written plainly and is now named
  `test_files_without_defects_are_the_task_frames_written_plainly`.
- **Open:** the time and memory of `insbench generate --level 4` at
  1 000 000 policies were not measured; it holds one more full policies
  frame (the clean one) and four `Int64` columns while it writes.
  *Measured on 2026-12-22 (D-236): 17 s and 1.75 GB as CSV.*
- **Alternatives:** converting every integer-valued float64 column, or
  Parquet too; a second warning line; "N records of n policies"; leaving
  the bound to `make_task` (exit status 1 when DIR holds files).
- **Rationale:** the CSV rule with the smallest scope, so files without
  missing values stay byte-identical to v0.3's (§13.11), and the one-line
  warning contract of §10.9 and D-120.

## D-153 · 2026-12-16 · Fast-suite tests and golden snapshots of v0.4

- **Decision:**
  - `tests/conftest.py`: a test marked `v04_acceptance` is skipped without
    `--runslow` even if it lacks the `slow` marker, and without `--runv04`.
    So neither `pytest --runv04` nor `pytest --runslow` alone ever scores
    the worlds 3000–3019, even if a later test forgets a marker; tests with
    both markers behave as under D-124.
  - The stream spy patches `insbench.rng.spawn_key`, through which every
    `world_stream` and `sample_stream` passes, so it sees a stream created
    by any module; a positive control checks the stream order of §13.2. Its
    hypothesis variant imports `overrides` from `tests/test_properties.py`
    and sets the four rates to 0, with any mechanism.
  - `tests/test_properties.py`: every property test now draws `dgp_seed` and
    `seed` from `SEEDS`, which filters out 1000–1019, 2000–2019 and
    3000–3019 (hypothesis favours small integers, so it could draw them).
    The property test with the defect knobs on runs 15 examples with $n$
    from 1 to 2 000 and builds the twin in each; the A1 test keeps 25
    examples. A smaller $n$ would barely help: the cost is the world build.
  - Golden layout (`tests/golden/test_golden_corruption.py`): positions are
    0-based policy positions, stored as exact int64; each leaf of
    `achieved["observed"]` is a one-element column named by its path (for
    example `observed/errors/changed_cells/driver_age/substitution`), counts
    exact, shares and totals as floats, so a changed statistic gives one
    diff line. The missing files store the positions of every eligible
    column, as §13.11 says, so the columns of one block repeat one digest.
    `exposure_l2` recomputes the form of each changed policy with
    `corruption.recorded_days` on the three children of
    `corruption/exposure`, because the data cannot tell an `overlap` that
    ends at 365 days from a `full_term`; it asserts that the recomputed days
    equal the task's, checks the bounds by hand (365 days for `full_term`,
    $D + 1$ to $D + 83$ for `overlap`), and leaves the values to the
    snapshot. Every test checks the stored positions against the card's
    counts.
  - `tests/golden/_golden.py` is unchanged. None of the six files holds a
    float NaN: positions are integers, and the stored values of changed
    cells exclude missing cells. The framework writes a float NaN as the
    token `NaN`, while §13.11 asks for null in the level-4 files
    `corruption_l4_d*`; null can be added additively when they are written
    (`compare` already reads `None` as NaN), and no existing file holds a
    float NaN, so none would change.
  - Level-4 golden files (written after the tuning, at the tuned preset):
    `world_l4_d{0,1,2}.json`, `severity_l4_d{0,1,2}.json` and `corruption_l4_d{0,1,2}.json`. `world_l4` and `severity_l4` read the clean data of
    every policy (`task.clean_data(task.data)`), so copies do not repeat
    rows; `corruption_l4` holds the observed `X`, the recorded days, the
    record ids and `achieved["observed"]`. For these, `_golden.py` now
    writes a float NaN as null (an additive change: a column without NaN
    is written as before, and no other file changed).
- **Measured:** the whole fast suite in one process (`pytest -q -p
  no:randomly`): 4 372 passed and 147 skipped in 384 s, about 90–100 s more
  than v0.3. Per file against v0.3 (review run): the new
  `tests/test_task_defects.py` 53 s; `tests/test_properties.py` 29.5 →
  51.0 s; `tests/test_cli.py` 16.3 → 30.4 s; `tests/test_card.py` 2.6 →
  8.8 s; the new `tests/golden/test_golden_corruption.py` 5.2 s. The twins
  of the seven-way `test_clean_data_of_the_data_is_the_twins_data` are
  cached per mechanism (four builds instead of seven). §13.12 puts these
  tests in the fast suite, so none is marked `slow`.
- **Alternatives:** the v0.3 gate pattern, where only the `slow` marker ties
  a test to `--runslow`; a spy on `sample_stream` in each module; seeds
  without the filter; $n$ capped at 1 000; a JSON column kind in
  `_golden.py` (not an additive change); the exposure form inferred from
  the data; null for NaN now.
- **Rationale:** the gate cannot be lost through a forgotten marker; one spy
  point sees every stream; acceptance seeds stay out of every test.

## D-154 · 2026-12-16 · `tests/test_acceptance_v04.py`

- **Decision:**
  - 22 tests, all marked `slow` and `v04_acceptance` (the module's
    `pytestmark`): A2 (seven settings: level 3 with `missing_rate` 0.1 under
    each mechanism, with `error_rate` 0.05, with `duplicate_rate` 0.05, with
    `exposure_error_rate` 0.05, and the level-4 preset), A3 (two: `Oracle`,
    and the evaluation on the clean truth), L4.1 (two: the fits, and the
    warnings), L4.2 (one per model, six), L4.3 (a)–(d) (four) and the
    frequency check. Each world and its twin are generated and fitted once
    (`functools.cache`), and every criterion reads that row; on failure a
    test prints the per-world table.
  - Warnings: `test_l41_fits_warn_only_about_levels_without_claims` fails on
    any warning of any fit, observed or twin, except the D-045
    `RuntimeWarning`s of the flat `PoissonGLM` and `PoissonGAM`, the
    level-3 precedent (D-123). A warning cannot be traced to the defect
    rules by its text, so "no warning may come from the defect rules"
    (D-141) is checked by allowing none but D-045.
  - A3 checks the report equality for every observed fit on both splits,
    the two models without hc columns included, and recomputes the
    frequency Excess as $\sum 2e\,h(\lambda, \hat\lambda)/\sum e$ with
    $h(\lambda, \hat\lambda)$ of §8.1 written as $(\hat\lambda - \lambda) -
    \lambda\,\mathrm{log1p}((\hat\lambda - \lambda)/\lambda)$ and
    `math.fsum` (rtol 1e-12). This is not the series form that §8.1 uses
    near $\hat\lambda = \lambda$, so the recomputation does not share the
    metric's code; it still cancels as $\hat\lambda \to \lambda$.
  - A2 compares the distinct policies of each part by mapping copy ids to
    their policy and keeping first appearances, independently of the
    `clean_data` it also checks; the test parts are compared array for
    array as well.
- **Measured** (smoke run on tuning worlds only, at small sizes): the world
  row of `dgp_seed` 5 and 6 at 20 000 policies took 22 s and 43 s, with no
  `Oracle`, L4.1 or A3 failure, no unexpected warning and a largest
  relative Excess error of 4.1e-16; A2 held in all seven settings on
  `dgp_seed` 7 at 20 000 policies; the frequency check on `dgp_seed` 5 at
  100 000 policies gave 0.088572 against 0.088854, inside ±2 %. Before the
  acceptance run the module had not run on 3000–3019 nor at 200 000
  policies. Runtime, peak memory and results of the acceptance run
  (2026-12-17, commit 188c55d, one process on a 10-core laptop with 16 GB):
  978.7 s for the module, of which
  959.7 s for the table of the twenty worlds (about 48 s per world), with a
  peak resident set of 6.06 GB, about twice the designs' 3 GB; all 22
  tests pass, L4.2 in 20 of 20 worlds for each model, no unexpected
  warning (spec §13.12, Results).
- **Open:** the docstring of `_recomputed_excess` calls the log1p form "the
  form of §8.1 that keeps its accuracy for mu near y"; §8.1 uses a series
  there, and the log1p form cancels as $\hat\lambda \to \lambda$.
- **Alternatives:** failing only on warnings identified as coming from the
  defect rules, and recording the others; A3 on the L4.1 fits only; the
  form $\lambda\log(\lambda/\hat\lambda) - \lambda + \hat\lambda$;
  distinct policies through `clean_data`.
- **Rationale:** the strictness of `filterwarnings = error` (D-123); the
  same invariant over a superset of fits at no extra cost; a check that
  does not rest on the code it checks.

## D-155 · 2026-12-16 · Benchmarks at level 4 and the worlds 3000–3019

- **Decision:**
  - `benchmarks/score_table.py` is the single source of the level-4 models
    and of the twin (`L42_MODELS`, `L41_MODELS`, `TWIN_OVERRIDES` with every
    defect knob 0.0, `fit_and_score`, `frozen_time_scores`,
    `defect_shares`); `learning_curves.py` and `level4_tuning.py` import it
    by putting `benchmarks/` on `sys.path`.
  - `score_table.py` at level 4 generates each world twice (the task and its
    twin), runs the three targets by default, and fits the twin for every
    model key, `Null` included. The top-level keys
    of a line hold the observed→observed Scores, so the generic summary
    reads level-4 lines; the three Scores, both sides of the drop and the
    out-of-time fits sit in a nested `level4` block. `--ceilings-only` fits
    nothing and generates no twin.
  - `fit_and_score` records every exception as a NaN Score with its text
    (as `drift_table.py`, D-122), not only the `ValueError` and
    `RuntimeError` of levels 0–3; L4.1 fails on an exception or on a
    prediction that is not finite and > 0. The observed→clean prediction
    runs in its own `try` after the observed Score, and its failure goes to
    `observed_to_clean_error`, so the report-only Score never touches
    `score`, `prediction_ok` or `error`, which L4.1 and L4.2 read (the first
    version tied them).
  - The hc statistics of a training part drop missing values before they
    count labels (the first version counted NaN as a label).
  - `learning_curves.py` at level 4 uses the pseudo-target "L4.2": the six
    L4.2 models, observed and `<key>-clean` (the twin), one line per world
    and size, no ceilings (the summary shows the training claims instead);
    `--target` is refused with level 4.
  - `drift_table.py` accepts `--levels 4`, while the default stays 0–3 (the
    drift criterion); with defects the frozen-time oracle takes τ̄ from
    `clean_data(train)` and predicts `clean_data(test)`, as L4.3 (c). The
    criterion, screen and confirmation lines read levels 0–3 only; level 4
    gets its own line, "reported, no criterion" (the first version pooled
    level 4 into the criterion).
  - `realism.py` at level 4 computes every existing statistic on
    `clean_data(task.data)` (the twin's data), so they describe the
    generator as at levels 0–3, and adds a defect table: claimant policies
    with a zero-claim copy against freMTPL2's 1.37 % bound, the share of
    recorded exposure above 1 against $\varepsilon/2 \cdot P_{>1}$ and
    freMTPL2's 0.181 %, the mean excess against the model's 0.1085 and
    freMTPL2's 0.114 years, and the realised defect counts; the statistics of
    a defect whose knob is 0 are `None`. freMTPL2's exact-twin share of
    6.01 % is not shown: it counts equal feature rows, not copies of one
    policy. The changed-cell share excludes no-ops, so it lies somewhat
    below `error_rate`; the tuning screen counts selected cells, no-ops
    included, as §13.10 says.
  - `generation.py` measures levels 0–4 by default and times `observe` by
    wrapping `insbench.task.observe` around the `make_task` call in the
    child process.
  - Worlds 3000–3019: `score_table.py` and `learning_curves.py` run only the
    level-4 protocol there (level 4, `seed` = `dgp_seed`, no overrides;
    every model and target in `score_table`, sizes among the defaults in
    `learning_curves`) and refuse anything else with exit status 2,
    overrides included, which they only warn about on 1000–1019 and
    2000–2019; the sample seeds 3000–3019 are refused on every other world.
    `drift_table.py` and `realism.py`, which have no v0.4 protocol, refuse
    these worlds entirely, and their seeds on other worlds.
- **Spec amended:** §13.12 listed `drift_table.py` and `realism.py` among
  the tools that refuse 3000–3019 "outside protocol mode"; with no protocol
  of their own they refuse them always. A first `drift_table.py` ran level
  4 there with the stress settings F, S and P, which replace the preset's
  drift knobs. §13.12 now says that these two tools refuse the worlds
  entirely. Warnings other than D-045 are listed per model and data
  version for review and do not fail L4.1 in the tools, because a warning
  cannot be traced to the defect rules; the acceptance test fails on them
  (D-154). L4.1 of §13.12 now says so.
- **Measured** (tuning worlds, on a machine loaded by other agents):
  `score_table.py` at level 4, worlds 0–1, `seed` 0, 10 000 policies: 113 s
  for the two worlds; `learning_curves.py --levels 4`, worlds 0–1, 5 000 and
  10 000 policies, two workers: 128 s. A level-4 process that fits
  `PoissonGAM-nohc` at 200 000 policies peaks at about 4.2 GB (twin) and
  3.8 GB (observed), so `--workers` should stay at 3 or fewer on a 16 GB
  machine. `realism.py` at level 4, worlds 0–1, 20 000 policies: copies
  1.07 %, claimants with a copy 1.12 %, recorded exposure above 1 on
  0.190 % of the records (expected 0.181 %), mean excess 0.1083 years. At
  levels 0–3 the lines of all four scripts (timings dropped) and their
  summaries are identical to those of the v0.3 scripts.
- **Alternatives:** the models and the twin copied into each script; level 4
  at frequency only, or a file format of its own; catching only
  `ValueError` and `RuntimeError`; dropping a failed observed→clean Score
  silently; failing L4.1 on every warning other than D-045 in the tools;
  one learning-curve line per target; level 4 among the default drift
  levels, or twins in `drift_table.py`; `realism.py` statistics on the
  observed records; a warning for overrides on 3000–3019, as on the earlier
  acceptance worlds; a "v0.4 drift protocol" with the preset's own drift
  knobs.
- **Rationale:** one definition of the models and the twin; a long run
  records its failures instead of stopping; numbers that are only reported
  cannot create a criterion failure; D-129 pre-registers 3000–3019, so only
  the protocol of §13.12 may touch them (D-090).

## D-156 · 2026-12-16 · `benchmarks/level4_tuning.py`

- **Decision:**
  - Commands `candidates`, `screen`, `confirm` and `summary`. The candidates
    are the decimal literals of §13.10 (`CANDIDATE_LITERALS`; a doctest
    checks `candidate_rates` against them). Defaults: the screen on worlds
    0–99, the confirmation on worlds 0–19 with the noise seeds 1–20, both at
    200 000 policies.
  - `check_preset` refuses to run when the level-4 preset differs from level
    3's knobs and the a-priori values of §13.10 (`FIXED_KNOBS`) in anything
    but `missing_rate` and `error_rate`, so a changed preset cannot silently
    change what is tuned. `check_seeds` refuses every `dgp_seed` and `seed`
    outside 0–99, the simplest guarantee that no acceptance world or seed is
    touched.
  - The screen fits only the frequency `Null`, on the observed random and
    out-of-time splits, recorded for reading and not a criterion; L4.3
    (a)–(d) and the four shares within ±20 % (`SCREEN_BAND`) decide.
  - The twin is computed once per (world, sample seed) and serves every
    candidate (its lines have `candidate` null and the resolved twin knobs
    in their key): both tuned rates are 0 in the twin, so it is the same
    task for every candidate, and each further candidate saves about 40
    jobs.
  - One JSON line per (world, sample seed, model, data version, split); a
    job generates one task and fits its missing models, the heaviest jobs
    first, in `--workers` processes of the spawn context; a rerun computes
    0 lines.
  - Verdicts: a pass or a fail only for a complete step at 200 000
    policies; partial or smaller runs print the numbers with "no verdict".
    A noise run whose fit fails gives no drop, and if any L4.2 model has
    fewer than 20 finite drops the confirmation has no verdict and names the
    short models (the first version gave a verdict on 19). A failed or NaN
    L4.2 fit in one of the 20 worlds counts as a world below 4 sd. The
    result line walks the candidates in order: the first that passes both
    steps, the next step to run, or "ask the owner" after candidate 8.
  - L4.1 in the confirmation fails on an exception or a prediction that is
    not finite and > 0; warnings other than D-045 are listed (D-155).
- **Observation:** with `seed` 0 every screen world has the same clean
  features, days and start days, and the observation draws depend on the
  sample seed only, so the realised defect shares are the same in all 100
  screen worlds (checked on worlds 0,
  1 and 7 at 20 000 policies): the ±20 % check is in effect one draw per
  candidate.
- **Estimates** (before the run, from smoke runs on a loaded machine): the
  screen about 2 s per world, about 3.5 min per candidate in one process;
  the confirmation about 34 min summed over processes for the first
  candidate (12–15 min wall with 3 workers) and about 21 min for each
  further one (7–10 min wall), in line with the 30–50 min of §13.12. The
  tuning result (rates, screen minima, sd_m, smallest ratios, warnings,
  runtime) is recorded in D-139 and D-140: candidate 7 (0.10, 0.045), with
  measured wall times of about 1 min per screen (4 processes) and 10–17 min
  per confirmation (2 processes).
- **Alternatives:** refitting the twin per candidate; one job per model (a
  task per fit) or one line per world; no fit in the screen; verdicts on
  partial data; failing the candidate on any failed noise fit, or "not
  confirmed" with fewer than 20 drops; only a warning on a changed preset;
  refusing only the acceptance ranges.
- **Rationale:** the rule of §13.10 as it was fixed before any run,
  resumable and cheap to continue, with no way to mistake a smoke run for a
  result or to touch an acceptance world.

## D-157 · 2026-12-17 · Scope of v1.0, version line and reserved seeds

Amended by D-217 (2026-12-22): the range 4000–4019 has no test left and stays
reserved; 10000–10999 are used by W3 on the family of insbench.

- **Decision** (spec §14, §14.1):
  - The stage delivers spec §14 on `stage/v1.0` (cut from `main` at
    9b877de). Levels 0–4 are those of v0.4; §14 adds no criterion to them
    except the D-071 size (D-179). Not in v1.0 (§14.12): renewals and
    cancellations (D-128), a review by practising actuaries,
    co-maintainers, learning curves on suite cells, hidden-cell baseline
    results before the leaderboard opens, an enforced blind track.
  - Versions `1.0.0.dev0` (first commit), `1.0.0rc1` (last), `1.0.0rc2`, …
    for repairs, `1.0.0` only by the order of D-164. The stage creates no
    tag, release, secret, real key, PyPI upload or anything public.
  - Reserved `dgp_seed`, one table (§14.1): 0–99 tuning and probes
    (D-023); 100–199 the margin test of the wide candidate rule only;
    1000–1019, 2000–2019, 3000–3019 acceptance of v0.1/v0.2, v0.3, v0.4;
    4000–4019 and 10000–10999 the wide family (the entry of D-174 step 5);
    5000–5019 the D-071 criterion (D-179); 27 100 000–27 199 999 the open
    tasks of `suite-2027.1` (`dgp_seed` = 27 100 000 + 1000c + w, `seed` =
    `dgp_seed` + 500, c = 0..5, w = 1..8); 27 900 000–27 949 999
    `suite-practice`; 27 950 000–27 999 999 `suite-tiny`. Hidden seeds are
    derived from a key (D-159) and are not in the table.
  - No world of 4000–4019, 5000–5019 or 10000–10999 is generated, loaded
    or scored before its registration entry is committed, and then only by
    the tests and tools of §14.14.1; the benchmark tools refuse them.
- **Alternatives:** one list of reserved ranges per design; rc tags.
- **Rationale:** one place to check every range (D-023, invariant 9); the
  release order needs `1.0.0` on an untagged commit first (D-164).

## D-158 · 2026-12-17 · Composition of `suite-2027.1`

Amended by D-217 (2026-12-22): no level uses the wide structure. All six cells
have the overrides `{}`; `WIDE_LEVELS` is gone. D-231: the open archives are
measured as 1.62 GB; the size of the hidden ones stays *(prov.)*. D-234 has the
measured resolution.

- **Decision** (spec §14.4):
  - Six cells: `L0`–`L3` (levels 0–3, random split), `L4` (level 4,
    random), `L4T` (level 4, out of time); 20 worlds per cell, 8 open and
    12 hidden: 48 open and 72 hidden tasks. 200 000 policies, test share
    `"0.2"` (40 000 test policies), three targets. One task is one world,
    one sample, one split. Labels `<cell>-<O|H><ww>` (`L2-O03`, `L4T-H11`).
  - Task knobs are `resolve_knobs(level, overrides)` of the cell, with
    overrides `{"world_structure": "wide"}` at a level of `WIDE_LEVELS`
    (D-174) and `{}` otherwise; `L4` and `L4T` share level 4's decision.
  - Practice suites `suite-practice` (one open and one hidden task per
    cell, 200 000 policies) and `suite-tiny` (the same at 2 000) carry
    `"practice": true` and accept only the public practice key
    `000102…1f`, which every other suite refuses.
  - Resolution *(prov.)* until the baseline run (D-182) measures the sd of
    paired differences on the 8 open worlds of each cell: related models at
    levels 2–4 0.006 to 0.009; models of different classes 0.02 to 0.035;
    unpaired 0.003 to 0.04.
- **Alternatives:** 10 open and 10 hidden worlds; 20 hidden and few open;
  five cells (level 4 on one split only); 100 000 policies (no documented
  baseline or noise number applies, and `LightGBMTweedie` fits noise below
  about 100 000, spec §11); two splits of one hidden task (one training
  part would label the other's test part).
- **Rationale:** with sd(d) = 0.0135 a cell mean of 12 hidden worlds
  resolves about 0.009 (20 worlds: 0.006), hence two decimals (D-167);
  open worlds are unlimited anyway; `L4T` tests extrapolation in time.
  Sizes about 1.31 GB hidden and 1.58 GB open *(prov.)*.

## D-159 · 2026-12-17 · Derivation of hidden seeds

- **Decision** (spec §14.5):
  - F(κ, f_1, …, f_k) = HMAC-SHA-256(κ, f_1 ‖ 0x1F ‖ … ‖ 0x1F ‖ f_k),
    fields non-empty ASCII 0x21–0x7E, first field `insbench.suite.v1`,
    second the purpose; u128(d) = `int.from_bytes(d[:16], "big")`.
  - Descriptor, canonical JSON (sorted keys, compact, ASCII): `build` (1),
    `generator` (the definition's recorded version, `"1.0.0"`),
    `knobs_sha256` (the resolved knobs restricted to the recorded list
    `knob_names`), `level`, `n_policies`, `sample_streams`, `split`
    (`kind`, `test_size` as a decimal string), `suite`, `task`. The
    definition records `descriptor_sha256` per hidden task, and T = F(K,
    "insbench.suite.v1", "task", suite, task, descriptor_sha256) uses the
    recorded value.
  - Descriptor check at build, verification, truth and scoring: every name
    of `knob_names` exists, every other knob is at its preset default, and
    the recomputed descriptor hashes to the recorded value; otherwise
    `SuiteMismatch("descriptor")`.
  - `dgp_seed` = u128(F(T, …, "dgp_seed", str(a))) for the smallest a in
    0..15 that builds without `WorldError`, written to the manifest as
    `world_attempt` and read, never searched, afterwards; `seed` =
    u128(F(T, …, "seed", "0")); order keys F(T, …, "order", str(j));
    commitments F(K, …, "commitment", suite) and F(T, …, "commitment").
    The practice-key vectors are recomputed for this descriptor and pinned
    in `tests/suite/vectors.json`.
- **Alternatives:** a hash of the live knob set (a knob added in 1.x would
  move every hidden seed); independent random seeds in one JSON secret (144
  numbers, no binding to the task, no commitment); HKDF or SHAKE-256
  (equivalent, a second primitive).
- **Rationale:** one secret per suite; each seed is bound to what
  determines its data, so an operator error (another size, split or knob
  set) gives unrelated seeds, never a related task, and the descriptor
  check catches it; 128 bits fill the seed range of D-008.

## D-160 · 2026-12-17 · Secrecy of the sample of a hidden task: relabelling and keyed sample streams — owner-approved

Amends D-008 (hard invariant 2), for hidden suite tasks only.

- **Decision** (spec §14.5):
  - Always for hidden tasks: a secret relabelling (published `policy_id` =
    1 + rank of the order key; rows in ascending published id, frozen; a
    copy is `COPY_ID_OFFSET` + the published id of its policy) and claim
    ids renumbered 1..m in each published claims file. Open tasks keep
    generator ids and plain streams, so they equal `make_task`.
  - `class KeyedSeed(int)` in `insbench/rng.py` (internal). A sample stream
    of a `KeyedSeed` s with spawn key k takes the entropy E(s, k) =
    u128(HMAC-SHA-256(s as 16 bytes big-endian, b"insbench.keyed-stream.v1"
    ‖ be32(k_0) ‖ … ‖ be32(k_m))); spawn key and PCG64DXSM are unchanged.
    `world_stream` refuses a `KeyedSeed` (`TypeError`), `Task.__repr__`
    prints `seed=<keyed>`, `Card` refuses it (D-178). A plain `int` runs
    the code of v0.4.
  - `sample_streams` is `"hmac-sha256-v1"` for every hidden task of
    `suite-2027.1`, `suite-practice` and `suite-tiny`, fixed by the
    definition, and `"plain"` for every open task. `docs/suite.md` lists
    what stays exposed (the order of ties on the boundary day of the
    out-of-time split, at most log2 C(m, k) bits, 3.8 bits in a probe at
    20 000 policies; exposure streams; amount ratios; spec §14.5).
- **Owner's answer** (2026-12-17, O5 of spec §14, option (a)): both amendments of owner text.
  Invariant 2 gains: for hidden suite tasks a sample stream may take its
  entropy from HMAC-SHA-256 of the seed and the stream key instead of the
  seed itself; the default path is unchanged and world streams refuse a
  keyed seed. "Only the features and the exposure of the test part are
  published" gains "and the start date" (D-161).
- **Alternatives:** (b) start date published, plain streams (the secrecy of
  frailties, claims and clean level-4 data would rest on PCG64DXSM not
  being inverted from published floats, and on a relabelling bounded only
  heuristically, 2^88); (c) neither (`L4T` without dates); a public knob
  `sample_streams` (a public API change).
- **Rationale:** one stream's recovered state yields its E only; s or
  another E needs HMAC-SHA-256 inverted under a 128-bit key. Claim ids are
  global, 1..N over both parts (measured on tuning worlds 7 and 8), so
  without renumbering the training file reveals the test claims.

## D-161 · 2026-12-17 · Published files, manifest and column digests — owner-approved as to the start date

- **Decision** (spec §14.6):
  - Per task: `task.json` (`insbench.suite.task/1`; a hidden task has no
    seed and no world description), `train_policies`, `train_claims`,
    `test_policies` (`policy_id`, features, recorded exposure,
    `start_date`; no claim field); open tasks also `test_labels`,
    `test_claims`, `truth`, `card.json` and, in `L4` and `L4T`,
    `clean_policies`. CSV gzip level 9, `mtime=0`, no file name; floats by
    `repr`, read with `float_precision="round_trip"`. Per suite:
    `manifest.json` (`insbench.suite.manifest/1`; `status` `open-only`,
    `complete` or `retired`; `key_commitment`; the generator's version,
    commit, platform and lock hash; per file `bytes`, `sha256`, `rows` and
    one digest per column). One stored ZIP per cell and visibility: the 12
    archives among the 15 assets of the release `suite-2027.1` (with
    `manifest.json`, `postcodes-2000.csv.gz` and `README.txt`).
  - Column digest (`insbench/_digest.py`, shared with D-177): an exact
    column is {"kind": "exact", "n", "sha256"}, the SHA-256 of
    `canonical_bytes` (the dtype-independent form of D-011); a float column
    is {"kind": "float", "n", "nan_sha256", "abssum", "sum", "sumsq", "min",
    "max", "wsum"} over the non-NaN values, wsum = Σ v_i w_i with w_i =
    ((i · 2654435761) mod 2^32)/2^32. Two float digests are equal iff `n`
    and `nan_sha256` are equal, `min`, `max`, `sumsq` agree at rtol 1e-10,
    and `sum`, `wsum` differ by at most 1e-10 · max(abssum). A JSON
    document: the SHA-256 of its canonical skeleton (floats replaced by
    `"<float>"`) and the float digest of its floats.
  - Equality across platforms (gate G5) is by column digest; file `sha256`
    only for downloads and inside the pinned environment (D-163).
- **Owner's answer** (2026-12-17, O5 of spec §14, option (a)): the start date is published in
  the test part (see D-160).
- **Alternatives:** Parquet (a dependency); files in git (2.9 GB); byte
  hashes only (floats and zlib are not portable); all floats in the
  manifest; hashes of rounded floats (flaky at rounding boundaries); moments
  without `wsum` (blind to a row permutation); no start date (no `L4T`).
- **Rationale:** invariant 1 checkable without storing data: a manifest
  holds no data value.

## D-162 · 2026-12-17 · Truth custody and the truth gate

- **Decision** (spec §14.6, §14.9):
  - No truth file of a hidden task is stored anywhere. The step "Truth
    tables" of the job `score` regenerates each hidden task of the queue
    from K and the recorded descriptor (D-159) in the pinned environment
    (D-163) and requires equality with the manifest on `main`, by column
    digest (D-161), of: every column of `test_policies`; the exact digests
    of `train_policies.claim_count`, `train_claims.policy_id` and
    `train_claims.claim_date`; the row count of `train_claims`; the float
    digest of `train_claims.amount`. A mismatch raises
    `SuiteMismatch(kind)` (`descriptor`, `exact`, `float`, `rows`,
    `bytes`); nothing is scored; the queued entries get the non-counting
    event E900.
  - The scoring table of a task is a `TruthTable` (`policy_id`, clean
    exposure, `lambda_true`, `mu_true`, `pp_true`, in published order;
    `insbench/suite/_truth.py`), written as `<task>.truth.npz` (these five
    arrays, uncompressed) in `$RUNNER_TEMP` with mode 0600, read with
    `allow_pickle=False` and checked, deleted under `always()`, never
    uploaded.
- **Measured** (tuning worlds `dgp_seed` 7 and 8, `seed` 3, 5 000 policies,
  levels 2 and 4, random split 0.2): the test `policy_id`, every column of
  test `X` and the test exposure are equal across the two worlds; the
  training claims differ (233 against 238 at level 2, 204 against 211 at
  level 4). A gate on the test file alone cannot detect a wrong world.
- **Alternatives:** a gate on the regenerated test file only; an encrypted
  truth file as a release asset (no authenticated encryption in the
  standard library, a ciphertext public for ever, the key still in the
  job); a private branch or repository for the truth.
- **Rationale:** a regenerated truth that does not match fails closed, so a
  numpy stream change or a wrong world cannot rescale the leaderboard.

## D-163 · 2026-12-17 · One pinned scoring environment

- **Decision** (spec §14.9): one composite action
  `.github/actions/scoring-env/action.yml` installs the environment of
  every job that builds, verifies or scores hidden tasks (`suite-hidden.yml`
  modes `build` and `verify`, the job `score` of `leaderboard-score.yml`):
  runner label `ubuntu-24.04`; Python as named in the lock header; `uv pip
  install --require-hashes -r leaderboard/env/<suite>.txt`; no cache. The
  insbench wheel is built from the checked-out commit by a job `wheel`
  that holds no secret; its SHA-256 passes as a job output and is checked
  before the install. After the release the lock pins the hash of the PyPI
  wheel (runbook step 24). `suite-open.yml` does not use the action: it
  runs `main` on three systems at Python 3.11 with the lowest direct
  dependencies and at Python 3.14, the test that `main` still reproduces
  the suite.
- **Alternatives:** a container image (no container runtime on the
  development machine); `ubuntu-latest`; building the wheel in the job
  that holds the key; scoring with whatever `main` holds.
- **Rationale:** the code that derives and scores is the code that built
  the suite, and the job that sees the key runs no unpinned build back end.

## D-164 · 2026-12-17 · Build gating and release order

- **Decision** (spec §14.13):
  - Environments `suite-2027-1` (verification and scoring, branch `main`),
    `suite-2027-1-build` (build, the owner as required reviewer),
    `suite-practice`, `pypi`, `github-pages`. `insbench suite build
    --hidden` refuses a `complete` manifest, a key whose commitment differs
    from `key_commitment`, and an `insbench.__version__` other than the
    definition's `generator`; `sample_streams` comes from the definition
    (D-160), not from a workflow input. The build writes a draft release.
  - Order: (7a) "Release 1.0.0" merged untagged, commit X, manifest
    `open-only`; (7b) the hidden build at X; (7c) the pull request
    "suite-2027.1 manifest", commit X+1, where `tools/release_check.py`
    asserts that X..X+1 touches only
    `insbench/suite/data/suite-2027.1/manifest.json` and `CHANGELOG.md`;
    (7d) gate G5 on X+1, both halves; (7e) the draft published, `v1.0.0`
    tagged at X+1, PyPI (runbook steps 18–23). The definition becomes final
    in the pull request "suite-2027.1 key commitment" (the commitment and
    the 72 `descriptor_sha256`). The tag ruleset covers `v*` and `suite-*`.
- **Alternatives:** gate G5 before the tag and the suite after it (the
  tagged commit would not reproduce the suite); tag 1.0.0 with an open-only
  manifest and the complete one in 1.0.1 (a release for one data file);
  building from `1.0.0rc1` (the cards of a frozen suite would carry an rc
  version).
- **Rationale:** "generation of the whole suite is reproduced in CI" holds
  for the tagged commit, and 1.0.0 is usable on the day of the tag. The
  manifest cannot hold the hash of the wheel that contains it, so it
  records the builder commit and the lock hash. Cost: `main` carries
  `1.0.0` untagged for the hours between 7a and 7e.

## D-165 · 2026-12-17 · The master key: generation, purposes, rotation, retirement — owner-approved

- **Decision** (spec §14.5):
  - K is 32 bytes from `secrets.token_bytes`, written by `insbench suite
    keygen` as 64 lower-case hex characters to a new file of mode 0600; the
    command prints the commitment only. Every command takes `--key-file` or
    `--key-env`, never the value; no message echoes a key.
  - Purposes, closed lists in `insbench/suite/_keys.py` with a test: K
    derives `task`, `commitment`, `ledger-mac`; a task key T derives
    `dgp_seed`, `seed`, `order`, `commitment`. The practice key is refused
    for any non-practice suite.
  - Rotation: a key belongs to one suite name for ever; a new key is a new
    suite (`suite-2027.2`). A leak of K or of a task key retires the suite
    as of the leak; its table stays, marked retired.
  - Planned retirement: `insbench suite reveal` publishes task keys, never
    K; anyone checks them against the per-task commitments and rebuilds the
    tasks without K.
  - Import rule (`tests/test_hygiene.py`): `secrets` and `os.urandom` only
    in `insbench/suite/_keys.py`; `hmac` only in `insbench/rng.py` and
    `insbench/suite/`; `hashlib` only there and in `insbench/_digest.py`.
- **Owner's answer** (2026-12-17, O4 of spec §14, option (a)): custody in this repository
  (D-186); no key exists until the owner creates one with `keygen` in their
  own terminal (runbook step 17).
- **Alternatives:** a second secret for the ledger MAC; revealing K at
  retirement (it also keys the ledger MAC, D-169); a key from a named
  stream (reproducible, hence not a secret).
- **Rationale:** one secret per suite with a closed set of uses, a
  retirement that never exposes the MAC key, and a key that is a function
  of nothing.

## D-166 · 2026-12-17 · Submission format

- **Decision** (spec §14.7):
  - A submission is a pull request, never merged, that adds
    `leaderboard/submissions/<submission_id>/`: `submission.json` (schema
    1: `suite`, `submission_id`, `method`, `authors`, `team`,
    `description`, `code_url`, `paper_url`, `track`, `declarations`
    {`uses_generator_code`, `uses_other_worlds`, `uses_open_truth`,
    `uses_external_data`, `per_task_manual_tuning`, `derived_from`},
    `licence` (exactly `"CC0-1.0"`, D-167), `packed_with`, `files`
    {`sha256`, `n`}) and one `<task>.<target>.npy` per task and target.
  - `.npy` format 1.0, little-endian float32, exactly 128 + 4 n_test bytes
    (160 128 at 40 000 test policies), the header compared byte for byte,
    aligned by position with the published test file. Values finite;
    frequency in [1e-9, 1e3], severity and pure premium in [1e-6, 1e12].
  - A cell is entered whole for a target; an entry has at least one
    complete hidden cell; a full entry is 360 files, 57.6 MB.
  - Error codes E101–E105, E201–E211, E302–E309, E401–E405, E499,
    E501–E504, E900 with fixed messages (§14.7.4). Library
    `write_predictions`, `finalize_submission(..., licence=,
    declarations=)`, `read_submission`; flags `--licence`, `--declare
    KEY=BOOL`. The bot reads `refs/pull/N/head` by a bare filtered fetch and
    `ls-tree -z`.
- **Alternatives:** CSV predictions; merging entries into `main`;
  predictions as release assets.
- **Rationale:** a fixed byte layout is validated without parsing
  participant text or running participant code, and an unmerged pull
  request keeps participant files off `main`.

## D-167 · 2026-12-17 · Scoring rules `2027.1-r1`, licence and mode of operation — owner-approved

- **Decision** (spec §14.8):
  - Per task and target only the Score of spec §8 and §10 (pure premium at
    power 1.5), from the helpers of `insbench.metrics`. Per cell, keyed by
    the label string (`L4` and `L4T` distinct): m_c and s_c, the mean and
    sd (n − 1) over worlds of max(S_w, 0). Hidden cells are published to
    0.01 (decimal half-even) with `n_worlds` and `n_floored`; open cells
    per world to four decimals. Sort key: the mean of the six hidden
    frequency cell means; cells not entered sort last. No number across
    targets, no ladder. `Rules(version="2027.1-r1", floor=0.0,
    hidden_decimals=2, open_decimals=4, pure_premium_power=1.5)`.
  - Quotas: E501 3 scored per account per 90 days; E502 3 scored per day
    over all accounts *(prov.)*; E503 10 rejected per account per 7 days.
    The rules page states the upward bias of the floor, shows "open −
    hidden" with its standard error, and states the residual gain by
    selection, about 0.01 to 0.02 on a hidden cell mean.
  - Prediction files under CC0-1.0, set by the submitter (E210). Scoring
    is unattended. The leaderboard stays off (`LEADERBOARD_ENABLED` unset)
    until the owner opens it (runbook step 25). Disputes by issue;
    corrections as amendment files on `main`; entries never deleted, only
    marked withdrawn or redacted.
- **Owner's answer** (2026-12-17, O7 of spec §14, option (a)): rules `2027.1-r1` as drafted,
  submissions under CC0-1.0, unattended scoring.
- **Alternatives:** (b) attended scoring (the owner a required reviewer of
  `suite-2027-1`); (c) CC-BY-4.0 (attribution owed per entry by anyone who
  republishes); (d) no public licence (no archive can be redistributed);
  no floor (one world would dominate an unbounded mean); a finer grid
  (n_test + 2 full-precision Scores reveal the test truth); ranks.
- **Rationale:** one number per task and target, aggregated per cell at
  the precision a cell resolves (D-158); the floor, whole cells, the grid
  and the quotas each limit probing.

## D-168 · 2026-12-17 · Scoring pipeline

- **Decision** (spec §14.9):
  - `submission-check.yml`: on `pull_request`, no secret.
    `leaderboard-score.yml`: on `workflow_run` of "Submission check", a
    daily `schedule` and `workflow_dispatch` (modes `sweep`, `reference`,
    `rescore`). Both are guarded by `vars.LEADERBOARD_ENABLED`.
  - Jobs: `validate` (read token; pages through open pull requests oldest
    first, drops those with a terminal event, hands on at most 20; an
    unreadable pull request gets the terminal code E499) → `reserve`
    (write token, no secret: closes the pull request, rereads it, requires
    the validated head SHA, writes a `reserved` event that counts for E501
    and E502) → `score` (environment `vars.LEADERBOARD_ENV`; the key only
    in the step "Truth tables", D-162) → `record` (turns `reserved` into
    `scored` or `void`, writes the result, comments). `n_decided` comes
    from `validate`.
  - E504 needs a completed "Submission check" run whose head SHA, head
    repository and actor match and in which a job started on a runner.
    Accounts younger than 30 days *(prov.)* need the label
    `leaderboard:allow-new-account`. Pull requests whose last event is a
    rejection or E504 are closed after 30 days *(prov.)*.
  - Comments: every echoed value through `ascii()`, cut at 80 characters,
    in a fenced block; the body cut at 20 000 characters *(prov.)*; hosts
    unlinked unless on an allow-list. A sketch per file (64 fixed positions
    and the mean log prediction) that agrees to 1e-3 with an earlier entry
    of another account sets `derived: auto`. All access to GitHub goes
    through the `Forge` protocol (`GitHubForge`, `LocalForge`).
- **Alternatives:** `pull_request_target`; scoring on merge; one job that
  validates, scores and records.
- **Rationale:** no participant code runs; one step of one job sees the
  key; the quota is debited before a Score exists; a stale or unreadable
  pull request cannot stall the queue.

## D-169 · 2026-12-17 · Ledger, events and site

- **Decision** (spec §14.9):
  - Orphan branch `leaderboard-data`, created by the first job of
    `leaderboard-score.yml` that pushes (`reserve` or `record`):
    `leaderboard/results/<suite>/<id>[.rK].json` with `mac` = HMAC(K_mac,
    canonical record), K_mac = F(K, "insbench.suite.v1", "ledger-mac",
    suite);
    `leaderboard/events/<YYYY-MM>/<pr>-<head_sha[:12]>-<run_id>-<outcome>.json`
    with a `suite` field. Quotas, E404, E405 and `verify_ledger` are scoped
    to the suite. Amendments (withdrawn, redacted, track corrections) are
    files under `leaderboard/amendments/` on `main`.
  - `python -m leaderboard.build_site` (standard library only) escapes
    every value, prefixes CSV cells that begin with `=`, `+`, `-` or `@`,
    and writes `docs/leaderboard/index.md` (committed as the placeholder
    page `No results yet.` and overwritten only in workflow checkouts;
    `leaderboard.csv` and `leaderboard.json` are ignored by git).
  - `pages.yml` runs on `push` to `main` (paths `docs/**`, `mkdocs.yml`,
    `insbench/**`, `leaderboard/amendments/**`, `leaderboard/rules/**`), on `workflow_run` of "Leaderboard
    scoring" (completed) and on `workflow_dispatch`; it skips the deploy
    when the head of `leaderboard-data` equals the last deployed one. A
    daily `schedule`, written but commented out, is the fallback if the
    chained `workflow_run` does not fire (unverified until the practice
    round).
- **Alternatives:** the ledger on `main`; a record "signed by run id" (not
  checkable offline); a `site` job that calls `pages.yml` through
  `workflow_call`.
- **Rationale:** the workflow that holds the key never gets `pages: write`
  or `id-token: write`, and the workflow that deploys never names a key
  environment; a failed site build does not turn a scoring run red; the
  key holder can check the ledger offline.

## D-170 · 2026-12-17 · Tracks, reference rows and the mark `family-informative`

Amended by D-217 (2026-12-22): the mark is decided on the family of insbench.
The provisional expectation of the marks is replaced by the tuning result in
D-226.

- **Decision** (spec §14.8, §14.3):
  - Tracks by declaration: `blind` (the declarations
    `uses_generator_code`, `uses_other_worlds` and `uses_open_truth` all
    false; `uses_open_truth` means per-policy truth columns or cards of open
    tasks used as model input or training target; seeing one's own Scores
    on open tasks is allowed), `open`, and `reference` (maintainers, label
    `leaderboard:reference`). The site says "declared track"; tracks are
    not enforced.
  - Reference rows `baseline-null`, `baseline-glm`, `baseline-gam`,
    `baseline-lightgbm`, `baseline-glmm`, `family-prior`,
    `family-dictionary`, all made by `leaderboard/baselines/run.py` from
    the published files; the two family rows also use the generator code,
    which is their point (D-173).
  - A cell is marked `family-informative` when R-FR1 or R-FR2 (D-173)
    fails for it; the mark is written once, from the measured run, into
    `leaderboard/rules/suite-2027.1.json` (key
    `cells.<label>.family_informative`) before the leaderboard opens.
    Expected *(prov.)*: levels 1–4 marked, level 0 not.
- **Alternatives:** no blind track; an enforced blind track (needs code
  execution); a blind track that forbids seeing open-cell Scores (the site
  publishes them to four decimals); the mark in the suite definition
  (hashed and frozen before it is measured).
- **Rationale:** widening does not remove the advantage of reading the
  generator (D-172, D-173), so the defence is a visible pair of tracks and
  a visible mark, the route the owner approved (D-171).

## D-171 · 2026-12-17 · Knob `world_structure` — owner-approved as to the route

Amended by D-217 (2026-12-22): the wide family failed its realism checks, and
the knob was removed. The entry describes the experiment, whose code is at
commit ff91df2.

Amends D-133 (`KNOB_NAMES` 29 → 30) and D-060 (card schema 5, D-178).

- **Decision** (spec §14.2): the 30th knob, appended last, object-valued:
  `"narrow"` (the family of v0.1–v0.4, the default at every level through
  `_V10_DEFAULTS`) and `"wide"`. `"wide"` requires `interaction_order ==
  2` and a level in `WIDE_LEVELS`, the set fixed by D-174; otherwise
  `ValueError`. Under `"narrow"` every draw is that of v0.4: new
  sub-streams open only under `"wide"`, and the frozen manifest (D-177)
  proves it. The knob is a column of `list_levels()` and a key of `knobs`
  in the card. A test keeps `set(KNOB_NAMES)` disjoint from the fixed
  columns `level`, `name`, `since`, `available`, `structure`,
  `description`.
- **Owner's answer** (2026-12-17, O1 of spec §14, option (a)): widening is an off-by-default
  knob plus tracks. Levels 0–4 stay bit-identical; a suite cell uses
  `"wide"` only at a level that passes its level criteria on the fresh
  worlds 4000–4019; FR1 is confirmed on the family worlds 10000–10999;
  blind and open tracks by declaration and the mark `family-informative`;
  the no-go rule of D-174 stands. D-171 to D-174 are approved as to the
  route; their constants stay *(prov.)* until the registration entry of
  D-174.
- **Alternatives:** the name `structure` (it overwrites the existing column
  of `list_levels()`); the values `"fixed"` and `"wide"` (the narrow family
  is random too); (b) tracks only, no knob; (c) `"wide"` as the new
  default of levels 0–4 (every world, snapshot, tuning record and four
  acceptance protocols redone, about 3–4 more weeks *(prov.)*).
- **Rationale:** invariants 2 and 8: the default path stays frozen while
  the suite uses the harder family where it qualifies.

## D-172 · 2026-12-17 · The wide family — owner-approved as to the route

Amended by D-217 (2026-12-22): not adopted. The text is the record of the
design; its code is at commit ff91df2.

- **Decision** (spec §14.2), only under `"wide"`; every constant *(prov.)*
  until the registration entry of D-174:
  - Step A. `lin`: |b| log-uniform on [0.15, 1.5], activity 0.7 outside the
    core features `driver_age` and `bonus_malus`, level-effect scale
    log-uniform on [0.5, 2]. `nonlin`: six shape families (anchor, convex,
    concave, sigmoid, hinge, cap) on [t_01, t_99], activity 0.7,
    candidates c = 0..49 with the floor `NU_MIN` = 0.25 on `g_smooth`
    (frequency only), `WorldError` when none qualifies. `inter`: pairs from
    the 35 feature pairs (36 minus `driver_age` × `licence_years`), product
    form, the youth prior of D-054 kept.
  - Step B (forms linear, threshold, hump with probabilities 0.4, 0.3, 0.3;
    combination product or minimum with 0.6, 0.4) is merged only if, on
    tuning worlds 0–9 at 200 000 policies, it lowers the advantage of the
    pair-conditional dictionary (10 directions per pair) over
    `LightGBMPoisson` by at least 0.010 *(prov.)* and breaks no level
    criterion. The rule is fixed here, before step A exists.
  - Not widened: scalars, high-cardinality components, steps, order 3, the
    feature DAG (`X` equals that of the narrow task with the same seeds,
    D-020). Severity has its own wide structure without the floor; a drift
    world shares the base structure. New sub-streams only (`lin/<f>/wide`,
    `nonlin/<f>/wide[/c<cc>]`, `inter/pairs_wide`, `inter/term_<kk>/wide`
    and the `sev_*` counterparts); no new root. Under `"wide"` the
    direction of an effect is guaranteed for the two core features only.
- **Owner's answer:** see D-171 (O1 of spec §14, option (a), 2026-12-17).
- **Alternatives:** jitter of scalars (about 0.002 of the Score for a code
  reader, at the cost of comparability within a cell); the forms without
  the rule of step B.
- **Rationale:** measured with real fits on wide prototype worlds 0–9, a
  dictionary model built from the code still beats LightGBM by 0.012 to
  0.032 at level 2: widening hardens the benchmark without closing the
  gap, so extra forms must earn their frozen constants.

## D-173 · 2026-12-17 · Family-risk statistics FR1 and FR2 — owner-approved as to the route

Amended by D-217 (2026-12-22): FR1 and FR2 are computed on the family of
insbench. The statement that no constant of the family can meet R-FR2 is
corrected in D-226.

- **Decision** (spec §14.3):
  - FR1, the zero-data family prior. For worlds w_1..w_N of a level on one
    common sample: m_{−i}(x) = mean_{k≠i} log λ_{w_k}(x), pred_i = c_i
    exp(m_{−i}), c_i = Σ e λ_{w_i} / Σ e exp(m_{−i}); FR1_L = mean_i
    max(Score_i, 0), reported with the median and the share of worlds above
    the cap. R-FR1: FR1_{L,s} ≤ S_ref(L, s) − 0.08, where S_ref(L, s) is the
    highest mean of max(Score, 0) among the fitted baselines of spec §14.3.4
    (three at levels 0–2, four at levels 3–4) on the tuning worlds 0–19 of
    level L and structure s at 200 000 policies, both structures, measured
    before the registration.
  - FR2, the dictionary: the realised Score of the pair-conditional
    dictionary model (an additive part plus, for pairs selected from the
    training claims, k_dir = 10 *(prov.)* leading directions per pair
    learned from other worlds of the family), fitted on the task's training
    data; FR2(T) = mean over T of max(Score, 0) − S_ref(T). R-FR2, per cell:
    FR2(T_cell) ≤ −0.02 on the 8 open tasks of the cell, with S_ref(T_cell)
    from the scored baseline reference rows (D-170). A global-PCA number is
    reported as a second line.
  - The margins 0.08 and 0.02 are fixed here, before any measurement, and
    have no source. Both rules decide the mark of D-170 and nothing else.
    No constant of D-172 is tuned to FR1 or FR2 after the first
    measurement; the documentation states that no constant of the family
    can meet R-FR2.
- **Owner's answer:** see D-171 (O1 of spec §14, option (a), 2026-12-17).
- **Alternatives:** the rules as acceptance gates; FR2 as the global-PCA
  statistic (it misses the pair-conditional attack); FR1 confirmed on 20
  worlds (standard error about 0.018, too coarse for the rule; 1 000 worlds
  give about 0.0025, D-174).
- **Rationale:** both statistics measure what reading the generator gains;
  tuning the family to them would hide that gain instead of reporting it.

## D-174 · 2026-12-17 · Tuning, realism, registration and acceptance of the wide family — owner-approved as to the route

Amended by D-217 (2026-12-22): the tuning ended with the no-go of this rule. W2
and W5 lapsed; W1, W3 and W4 stay, W3 with its own registration entry.

- **Decision** (spec §14.2, §14.14.2), in this order:
  1. Measure on tuning worlds with the real builders (FR1 and class
     ceilings on 0–99; the baselines of `score_table.py` on worlds 0–19
     of both structures at five levels and `L4T`, which give S_ref(L, s); every level, drift, level-4 and severity criterion;
     condition numbers; `WorldError` count; the candidate-rule margin on
     0–199).
  2. Realism checks, fixed here, each in at least 95 % of wide worlds: R1,
     per rating feature the ratio of largest to smallest relativity within
     the range of the narrow family at the same level (worlds 0–99); R2,
     the same for the largest `lambda_true` of the reference sample; R3,
     each core feature has an effective relativity range (95th over 5th
     percentile) of at least 1.25 *(prov.)*. A failed check is repaired in
     the wide constants only; realism wins over FR1.
  3. At most two tuning passes over 0–99.
  4. Exit: a level that still fails is left out (narrow cells, `"wide"`
     refused). No-go: if levels 0 and 2 do not both qualify, the knob and
     card schema 5 are removed before rc1 ("tracks only").
  5. Registration: one decision entry (from D-187 on) with the commit of
     the final constants, the candidate levels, the criteria and their
     consequences, committed before any world of 4000–4019 or 10000–10999
     exists.
  6. Acceptance (§14.14.2): W1, narrow data identical (fast suite); run
     once: W2 on 4000–4019, the level criteria under `"wide"`; W3, R-FR1 by
     leave-one-out over 10000–10999 (standard error about 0.0025
     *(prov.)*), the mark only; W5, no `WorldError` in 10000–10999. A level
     that fails W2 or W5 is left out; nothing is retuned.
  7. Golden snapshots of the wide family for accepted levels only.
- **Owner's answer:** see D-171; the lead registers the two ranges (step 5).
- **Alternatives:** FR1 and FR2 as gates; unlimited tuning passes.
- **Rationale:** invariant 9 and the precedent of D-090 and D-129.

## D-175 · 2026-12-17 · Public interface at 1.0 — owner-approved

Amended by D-217 (2026-12-22): the knob `world_structure` is not part of the
public interface of 1.0.

Amends D-039 (the top-level namespace) and the overview's "Public API"
block (revised in its note of 2026-12-17).

- **Decision** (spec §14.10):
  - `insbench.__all__`: 15 entries, the 8 names of 0.4, `evaluate`,
    `evaluate_severity`, `evaluate_pure_premium`, `Calibration`,
    `WorldError`, `ReproducibilityWarning` and `__version__`.
    `insbench.baselines.__all__`: 12 names, unchanged. Every other module
    is internal; type annotations of stable names are part of the contract.
  - Added: `Dataset.from_frame(frame, *, claims=None, feature_dag=None)`;
    top-level scorers with a positional-only prediction and required
    keywords; the knob `world_structure` (D-171); the provisional package
    `insbench.suite` (`load_part` returns a `Dataset`; no `UnlabeledPart`)
    and the provisional command `insbench suite`.
  - Breaking: `Dataset.claim_count: NDArray[np.int64] | None`; without
    counts `claims is None`, `predict` works and anything that needs labels
    (`fit`, `Task.evaluate*`, `Task.ceilings`, `coefficient_recovery`)
    raises `ValueError` (spec §14.10.2). The prediction is positional-only
    in `Task.evaluate`, `Task.evaluate_severity`,
    `Task.evaluate_pure_premium`. `Null.rate` is removed. The LightGBM
    argument and attribute `params` become `hyperparameters`. Member
    verdicts in §14.10.3; snapshot `tests/api/public_api.json`.
- **Owner's answer** (2026-12-17, O2 of spec §14, option (a)): the whole bundle, the breaking
  items included, and the declaration of internal modules.
- **Alternatives:** (b) additions only, with a separate provisional type
  `insbench.suite.UnlabeledPart` (two dataset types; `Null.rate` and
  `params` frozen for major 1); (c) additions and renames with the separate
  type; placeholder zero counts (`fit` would train on invented labels);
  top-level scorers with optional claims (no consumer).
- **Rationale:** one break before the freeze; the cost is that every typed
  reader of `claim_count` handles `None` (about 38 uses in the package).

## D-176 · 2026-12-17 · Stability contract and versioning

- **Decision** (spec §14.11; `docs/stability.md`):
  - SemVer 2.0.0 from 1.0.0 with a data clause: within a major version the
    same call with integer seeds returns the same data in a verified
    environment (exact columns bit for bit, floats at rtol 1e-10). Four
    version axes: package, card schema, suite id, leaderboard rules.
  - `VERIFIED_NUMPY` (`insbench/_numpy.py`) lists (major, minor) pairs; at
    rc1 only those that the local checks L1 and L2 and the reference
    environment (macOS arm64, numpy 2.5.3) verified, labelled
    "macOS arm64 only, CI pending", final in the release pull request after
    gate G2. Outside the list one `ReproducibilityWarning(UserWarning)` per
    process, keyed on numpy only. The requirement stays `numpy>=2.1,<3`.
  - pytest filters that warning by message with a builtin category
    (`"default:numpy .* is not a verified numpy:UserWarning"`); a test
    asserts that no filter names a category inside `insbench`.
  - Deprecation: `FutureWarning` for two minor releases and at least six
    months *(prov.)*, helper `insbench/_deprecation.py`.
  - Outside the contract: pickles across versions (D-150), internal
    modules, provisional names, performance, card bytes, baseline numbers.
- **Alternatives:** an upper numpy bound per release (breaks installs at
  every numpy release, D-006); a filter by an insbench warning class
  (pytest imports the package while it reads its configuration, which
  destroys coverage).
- **Rationale:** the roadmap's switch to semantic versioning, with
  invariant 1 stated as a promise that names its environments.

## D-177 · 2026-12-17 · Data freeze — owner-approved

Amended by D-217 (2026-12-22): there is one structure, the frozen default path
of levels 0–4.

- **Decision** (spec §14.1, §14.12):
  - No change on the default path of levels 0–4 in this stage or within
    major 1 (invariant 8); no new acceptance run of levels 0–4 (gate G4
    re-runs the existing ones unchanged).
  - `tests/golden/frozen_major_1.json`, written by
    `tools/frozen_manifest.py` in the first commit from the v0.4 state and
    checked by `tests/test_frozen.py`: per golden cell the column digests
    (D-161) of the data, claims, truth, split ids and clean data of defect
    tasks, and the JSON digest of the card without its version fields.
  - Every constant without a source gets the status "frozen, no source"
    in `docs/calibration.md` (statuses `sourced`, `frozen, no source`,
    `not calibrated`) and a line in `docs/limitations.md`: `target_sev`
    2 000, the constants of D-091 and D-132, κ = −0.12 and the drift
    settings, the level-4 rates. The readings of D-095 and D-107 are
    confirmed. Spec §11 becomes the status table of §14.12.
  - `MAX_CONDITION` stays 1e4; the largest condition number over worlds
    0–99, five levels and both structures is recorded in §14.2.
  - If gate G2 finds a platform difference in a snapshot of v0.1–v0.4, the
    repair is in the numerics of the generator, the snapshot and the
    frozen manifest are regenerated, and the change is logged as the last
    data change before the freeze.
- **Owner's answer** (2026-12-17, O6 of spec §14, option (a)): freeze as is; the readings of
  D-095 and D-107 are confirmed by this decision.
- **Alternatives:** (b) one calibration pass first (owner-supplied
  targets; presets, snapshots and acceptance redone, about 2–3 more weeks
  *(prov.)*); (c) freeze levels 0–2 only (a new wording of invariant 8,
  and three of six suite cells outside the data clause); `MAX_CONDITION`
  lowered to 1e3.
- **Rationale:** invariant 8; the suite and every published number rest on
  these data, and a constant without a source is stated, not hidden.

## D-178 · 2026-12-17 · Card schema 5

Amended by D-217 (2026-12-22): card schema 5 was removed before `1.0.0rc1`. The
strict set of knobs and the exact integer seeds stay (D-226).

Amends D-060 and D-142.

- **Decision** (spec §14.10.6): one package, one commit. `SCHEMA_VERSION =
  5`, `MIN_READABLE_SCHEMA = 4`, `_UPGRADERS = {4: _upgrade_4_to_5}`.
  `Card.from_dict` and `from_json` upgrade a schema-4 card; the
  constructor accepts schema 5 only; schemas 1–3 and newer schemas are
  refused. Schema 5 adds exactly the knob `world_structure` in `knobs`
  (and in `world["knobs"]`); `_upgrade_4_to_5` inserts `"narrow"` and
  changes nothing else; no `sample_streams` key. `Card.__post_init__`
  raises `TypeError` unless `type(dgp_seed) is int and type(seed) is int`
  (`bool`, numpy integers and every subclass, `KeyedSeed` included, are
  refused). Fixtures `tests/golden/cards_schema4/` are written by the code
  of 9b877de before `KNOB_NAMES` changes. An upgrader n → n+1 adds exactly
  what the newer writer produces for the same task. Under the no-go rule of
  D-174 schema 5 goes with the knob (`SCHEMA_VERSION` stays 4); the seed
  rule stays.
- **Alternatives:** two commits (a schema-4 card with 30 knobs in
  between); `sample_streams` in the card; refusing schema 4 as before.
- **Rationale:** one definition of schema 5, and cards written by 0.4 stay
  readable throughout major 1.

## D-179 · 2026-12-17 · D-071 decided: severity recovery on 1 000 000 policies and fresh worlds 5000–5019 — owner-approved

Answers D-071; amends spec §10.10 (criterion "Severity coefficients") and
§11.

- **Decision** (spec §10.10, §14.14.1):
  - The criterion runs on 1 000 000 policies (`make_task(0,
    n_policies=1_000_000, dgp_seed=d, seed=d)`, a `GammaGLM` on the
    training part of `split("random", 0.2)`, robust joint Wald p ≥ 0.001,
    threshold unchanged) in every world 1000–1019 and, in addition, in
    twenty fresh pre-registered level-0 worlds `dgp_seed` 5000–5019 with
    `seed` = `dgp_seed`, registered by this entry before any of them
    exists. The other level-0 criteria keep 200 000 policies.
  - The decision was taken after world 1015 failed at 200 000 policies
    (p = 1.06e-4) and is argued from the tuning worlds alone (the measured
    size of D-071). The result of world 1015 at the new size is accepted
    whatever it is; its portfolio contains its 200 000 policies, so the
    worlds 5000–5019 are the independent check.
  - Order: (1) this entry and both tests (`tests/test_acceptance.py`,
    `SEVERITY_RECOVERY_N_POLICIES`, `FRESH_SEVERITY_WORLDS`, marked `slow`)
    are committed before any world of 5000–5019 exists and before world
    1015 runs at the new size; (2) one run; (3) the results are committed as
    measured, here and in §10.10. A failure is reported as a failed
    criterion and investigated in the generator or the estimator; the
    threshold, the size and both world lists do not change again.
  - Gate G7 is "the D-071 criterion as decided on 2026-12-17 has been run
    and reported" (X12). No marker `d071`, no isolated job: the tests run
    with `pytest --runslow` (gate G4, the weekly job `slow`).
  - Implementation (lead, 2026-12-17): a cached table of its own,
    `_severity_recovery_table(worlds)`, so that the other level-0 criteria
    and their 200 000-policy table stay as they were (that table still
    prints the 200 000-policy p-value as a number, not a criterion); the
    model is fitted explicitly on the training part of `split("random",
    0.2)`; the fresh worlds have their own test function, so each world
    list reports its failures on its own. Cost on the tuning worlds 0 and 1:
    1.15–1.26 s and about 1.0 GB per world, p = 0.074 and 0.360.
- **Owner's answer** (2026-12-17, O8 of spec §14, option (c)): 1 000 000 policies with both
  conditions of D-071, plus the fresh worlds 5000–5019.
- **Alternatives:** (a) 1 000 000 policies on 1000–1019 only; (b) keep
  200 000 ("met in 19 of 20 worlds", the slow run red for good); D-071 left
  open under a marker `d071`; `xfail`; a multiplicity correction.
- **Rationale:** at 200 000 policies a correct world fails with probability
  about 0.003, one of 20 with about 6.5 %; at 1 000 000 the clustered test
  has nominal size on the tuning worlds (D-071). The fresh worlds add
  evidence untouched by the failure for about 2 min of compute *(prov.)*.
- **Result** (the one run, 2026-12-17, commit `895f76a`, macOS arm64, numpy
  2.5.3): both tests pass. Worlds 1000–1019: p ≥ 0.001 in 20 of 20, the
  smallest p 0.0453 (world 1001), world 1015 p = 0.331. Worlds 5000–5019:
  20 of 20, the smallest p 0.0645 (world 5003). 38 s and 1.36 GB peak for
  both tests. The per-world table was read by recomputing the same
  deterministic table after the run (spec §10.10).

## D-180 · 2026-12-17 · Documentation site and preprint

Amended by D-230 (2026-12-22): the docstrings no longer name internal modules, and the tables in them are Markdown.

- **Decision:** a mkdocs-material site with mkdocstrings under `docs/`
  (extra `docs`): `index`, `quickstart`, `stability`, `limitations`,
  `suite`, `acceptance`, `results/`, `leaderboard/{index,submit,rules}`,
  `api/`, `release`. README links point to files in the repository until
  the release pull request (a test). `tests/test_docs.py` runs the fenced
  `pycon` blocks (collected with `doctest.DocTestParser`; `--doctest-glob`
  does not read fenced blocks), requires an Examples section for every
  stable public object (a property counts when its class example reads it)
  and lists references from public docstrings into internal modules for
  removal. Docstring examples are one serial package after the code.
  Preprint: pandoc Markdown in `docs/paper/`, verified citations only, a
  must-not-claim list checked by `tests/test_paper.py`; publication is the
  owner's.
- **Alternatives:** Sphinx; README links to a site that does not exist yet;
  docstring examples written by each package in parallel.
- **Rationale:** a site whose examples the tests keep runnable, and no dead
  link before the site is published.

## D-181 · 2026-12-17 · CI, release workflow and gates

Amended by D-217 (2026-12-22): the weekly job `wide` is gone; gate G4 is the
jobs `slow`, `v03` and `v04`.

- **Decision** (spec §14.13):
  - `ci.yml`: `lint`, `test` (Python 3.11–3.14, coverage ≥ 90 %),
    `core-only`, `minimum-versions`, `golden` (three systems × both numpy
    ends), `golden-numpy` (Linux, every other verified minor), `test-os`,
    `docs`, `package`; the private matrix of D-185 while private.
    `nightly.yml` runs weekly (Mondays; the file keeps its name): `slow`
    (with the D-071 criterion, D-179), `v03` (the drift criterion
    included), `v04`, `prerelease`, and `wide` after the registration of
    D-174 (spec §14.13.3).
  - `release.yml`: tags matching `v[0-9]+.[0-9]+.[0-9]+` and
    `workflow_dispatch` with `dry_run`; trusted publishing in the
    environment `pypi`; no rc tags. Actions pinned by commit SHA; fixed
    runner labels; `timeout-minutes` on every job.
  - Gates: G1 lint, types, fast suite; G2 every golden snapshot on three
    systems at both numpy ends; G3 fast suite on macOS and Windows; G4 the
    slow suites; G5 the suite regenerated and verified, both halves; G6
    documentation and packaging; G7 the D-071 criterion run and reported
    (D-179). Local checks L1–L5: lower bounds; numpy 2.2–2.4; x86-64 under
    Rosetta 2; wheel smoke test; `mkdocs build --strict`. Run links of every
    gate go to `docs/release-records/<version>.md`; the sdist is checked for
    stray files.
- **Alternatives:** rc tags (an rc tag cannot pass `release_check`); a
  nightly schedule after the freeze; a gate G7 "D-071 answered".
- **Rationale:** after the freeze only a dependency can change, and a week
  is early enough; every gate leaves a record a reader can follow.

## D-182 · 2026-12-17 · Published baseline results

- **Decision** (spec §14.14; `docs/results/`): the seven reference entries
  of D-170 are fitted by `leaderboard/baselines/run.py` from the published
  files only, with the library defaults of v0.4 declared in each
  `submission.json`. Before the release, on the 48 open tasks:
  `docs/results/suite-2027.1-open.md` (generated; per cell the mean, sd and
  per-world Scores, the class ceilings, and the sd of paired differences
  per pair of baselines, which fixes the resolution of D-158) and W4
  (D-174). After the suite is published (runbook step 22), all 120 tasks
  as reference pull requests; hidden cells are scored by CI like any entry,
  and no hidden-cell result exists before the leaderboard opens. Learning
  curves on suite cells are not produced in this stage.
- **Alternatives:** extending `benchmarks/score_table.py`; predictions in
  git; hidden-cell results computed locally.
- **Rationale:** the reference rows take the path of any participant, and
  the open table is reproducible from public files.

## D-183 · 2026-12-17 · Layout and hygiene

Amended by D-217 (2026-12-22): the modules `tests/test_wide_*.py` were removed
with the family that they tested.

- **Decision:**
  - `insbench/suite/` (in the wheel, `data/<suite>/{definition,manifest}.json`
    as package data), `leaderboard/` (top level, not in the wheel),
    `tools/`, `benchmarks/`. Existing tests stay flat; new code gets
    `tests/suite/` and `tests/leaderboard/`; wide-family tests are
    `tests/test_wide_*.py`. PyYAML is a dev dependency; workflow tests never
    skip.
  - Hygiene tests (`tests/test_hygiene.py`), written by the opening package
    so that they bind from the first commit: the import rule of D-165; no
    insbench warning category in pytest filters (D-176); `set(KNOB_NAMES)`
    disjoint from the fixed columns of `list_levels()` (D-171); every
    workflow parses, pins actions by SHA and declares `permissions`; no
    workflow that names a key environment uses a cache, uses
    `pull_request_target` or checks out pull-request code.
  - `docs/decisions.md`, `docs/spec.md`, `CHANGELOG.md` and the overview
    are edited only by the lead at merge points; packages return their
    entries as text.
- **Alternatives:** new tests in the flat `tests/`; PyYAML optional with
  skipping tests.
- **Rationale:** rules that bind from the first commit cannot be broken
  unnoticed by a later package.

## D-184 · 2026-12-17 · Acceptance of v1.0

Amended by D-217 (2026-12-22): W2 and W5 lapsed; W1, W3 and W4 stay. Amended by
D-236 (2026-12-22): the tag `v1.0.0` needs X9–X12, and X13 closes the stage.

- **Decision** (spec §14.14): W1–W5 of the wide family (D-174), the D-071
  criterion (D-179) and the checklist X1–X14. `1.0.0rc1` needs X1–X8, all
  local; X12 (the D-071 criterion) is local and runs before rc1, so the
  rc1 report gives its result; `1.0.0` needs X9–X13. The overview's two
  acceptance clauses are X10 (an outside person submits to the practice
  leaderboard using only the documentation; what the person had to ask is
  recorded) and X11 (gate G5 on the release commit). No clause that needs
  a runner or the owner is replaced by a local stand-in: rc1 is reported
  as "accepted locally; X9–X11 and X13 pending". No threshold of X1–X14 or
  W1–W5 is changed after its run.
- **Alternatives:** a second account of a maintainer as the external
  participant (a rehearsal, not evidence); rc1 accepted on local stand-ins
  for the CI clauses.
- **Rationale:** invariant 9; the overview's clauses are met literally or
  reported as pending.

## D-185 · 2026-12-17 · CI during the stage — owner-approved

Amends D-004 (the repository becomes public at `1.0.0rc1`).

- **Decision** (spec §14.1, §14.13):
  - The owner repairs billing, or sets an Actions budget above zero, now
    (runbook step 1); Actions has refused jobs for billing since
    2026-12-16. The repository stays private until `1.0.0rc1` and becomes
    public at rc1 (step 8). The lead pushes `stage/v1.0` early and keeps a
    draft pull request `stage/v1.0` → `main` open, so that CI starts the
    moment billing works.
  - While private, `ci.yml` runs the reduced private matrix: every job of
    D-181 on each pull request except `test-os` (the full suite on macOS
    and Windows), which runs on pushes to `main`, by hand
    (`workflow_dispatch`) and weekly, and on pull requests only once the
    repository is public (one condition on `github.event.repository.private`).
  - Until Actions runs, the lead verifies locally (checks L1–L5) and every
    report says "verified locally (L1–L5); CI pending". Pages, required
    reviewers, environments with secrets and the outside practice round
    start at rc1.
- **Owner's answer** (2026-12-17, O3 of spec §14, option (a)): repair billing now, private
  until `1.0.0rc1`, public at rc1.
- **Alternatives:** (b) public now (free CI; the unfinished state and the
  working name visible); (c) private without Actions until rc1 (no
  cross-platform check until rc1, workflow defects found late, rc2 and rc3
  likely).
- **Rationale:** the golden snapshots of v0.3 and v0.4 have never run on
  Linux or Windows, and the first cross-platform run should precede the
  wide snapshots and the suite manifests (D-177). On the Free plan,
  environments with secrets and reviewers, Pages and fork pull requests
  need a public repository. A pull-request run of the reduced matrix costs
  about $1.0 *(prov.)* against $2.41 for the matrix of 0.4 as measured on
  the v0.2 tree (spec §14.13.2).

## D-186 · 2026-12-17 · Key custody and the home of the leaderboard — owner-approved

Answers the overview's open question "where to keep the hidden seeds and
host the leaderboard".

- **Decision** (spec §14.5, §14.9): this repository. The master key of
  `suite-2027.1` is the secret `INSBENCH_SUITE_KEY` of the GitHub
  environments `suite-2027-1` (verification and scoring, deployment branch
  `main`) and `suite-2027-1-build` (build, the owner as required
  reviewer), plus one offline copy held by the owner. Scoring runs
  unattended in Actions (D-167, D-168); the ledger is on the branch
  `leaderboard-data` (D-169); the site on GitHub Pages. No key exists until
  the owner creates one in their own terminal (runbook step 17); only its
  commitment enters the repository. The lead never creates, sees or stores
  a real key; the public practice key `000102…1f` is the only key in the
  repository. Trust rests on the environment's branch rule, the rulesets
  and the workflow design: one step of one job sees the key, no
  participant code runs, and the workflow that deploys Pages names no key
  environment.
- **Owner's answer** (2026-12-17, O4 of spec §14, option (a)): key custody and the
  leaderboard in this repository, as above.
- **Alternatives:** (b) a separate private scorer repository (a
  cross-repository token with an expiry, paid minutes, about 2–3 more days
  *(prov.)*); (c) offline: the key only on the owner's machine and
  `python -m leaderboard.sweep` run by hand (the safest custody, but
  scoring depends on one person and "scored in GitHub Actions" is not met
  literally).
- **Rationale:** the roadmap asks for scoring in GitHub Actions and a table
  on Pages. The code is the same for all three options (`Forge`,
  `--key-file`, `--key-env`), so (c) stays available at any time without a
  change, for example while Actions is unavailable.

## D-187 · 2026-12-17 · Column digest details

Implements D-161 in `insbench/_digest.py`.

- **Decision:**
  - `canonical_bytes` moves unchanged from `tests/golden/_golden.py`, which
    now imports it. Its one extension is `datetime64`, written as
    `b"M8ns:"` and little-endian int64 nanoseconds (NaT as the int64
    minimum), so units D, s and ns give the same bytes; the old code raised
    `TypeError` on such columns, so no existing digest changes (probe: 141
    columns, none differ).
  - Float moments use `math.fsum` of the IEEE element-wise products: the sums
    are correctly rounded and do not depend on the summation order of a
    numpy build. Row weights `((i·2654435761) mod 2^32)/2^32` are computed
    exactly in uint64; row 0 has weight 0. min/max are null when every
    value is NaN. Infinite values, and values whose square or weighted
    product overflows, raise `ValueError`.
  - Comparison is symmetric: |a − b| ≤ 1e-10·max(|a|, |b|) for min, max
    and sumsq, and ≤ 1e-10·max(abssum_a, abssum_b) for sum and wsum.
    Problem lines name the field and fixed text, never a data value.
  - `json_digest` collects the floats of a JSON document in the order of
    its canonical form (sorted keys), so the digest does not depend on
    insertion order; `bool` is not a float; keys must be strings. "In
    document order" in spec §14.6 means this canonical order.
- **Alternatives:** `np.sum` (order depends on the build); floats in
  insertion order.
- **Rationale:** the same digest on every platform (gates G2 and G5) and
  independence from key order.

## D-188 · 2026-12-17 · Frozen manifest of major 1

Implements D-177 and criterion W1 of spec §14.14.2.

- **Decision:** `tests/golden/frozen_major_1.json`, written once by
  `tools/frozen_manifest.py` from the v0.4 code and checked by
  `tests/test_frozen.py`.
  - 27 cells, every one with 5 000 policies and `seed` 0: the 15 presets
    `l{0..4}_d{0..2}`; three severity-knob cells (`severity_lognormal_tail`
    at level 1, `severity_gamma_tail` at level 2, `severity_targets` at
    level 0); six defect cells (`missing_l3_{mcar,mar,mnar}`, `errors_l3`,
    `duplicates_l2`, `exposure_l2`); three drift cells
    `timeline_l{0,2,3}_drift`. Each cell names its golden source files, and
    a test checks the list against the constants of
    `tests/golden/test_golden_*.py`.
  - Recorded columns: `data/X/<column>` and `data/{policy_id, exposure,
    claim_count, start_date}`; `claims/<column>`; `truth/<column>`;
    `split/random/{train,test}/policy_id` for every cell and
    `split/out_of_time/…` (test share 0.2) for `l0_d0`, `l2_d0`, `l3_d0`
    and the drift cells; `clean/…` and `clean/claims/…` for every cell with
    a positive defect knob; `card` = `json_digest` of `card.to_dict()`
    without `insbench_version` and `numpy_version`. 1 128 digests, 234 KB.
  - The tool exits 2 when the file exists (unless `--new-major`), and
    `--check` exits 1 on a difference. `tests/test_frozen.py` loads the
    tool by path (`tools/` is not a package), so the sdist ships `tools/`.
  - Cost: writing 19.8 s; the test 20 s for 45 tests, peak 598 MB.
- **Alternatives:** a SHA-256 per golden file (DF §2.4.6), replaced by the
  digests of D-161.
- **Rationale:** a second, independent check of the freeze that is
  insensitive to the 1e-13 differences between platforms and covers the
  claims, clean data and splits, which the golden files cover only in
  part.

## D-189 · 2026-12-17 · Hygiene scopes

Implements D-165, D-176 and D-183 in `tests/test_hygiene.py`.

- **Decision:**
  - `hmac` may be imported only in `insbench/rng.py` and `insbench/suite/`;
    `hashlib` there and in `insbench/_digest.py`. Both rules apply inside the
    package only: tests and tools may hash files.
  - `secrets` and `os.urandom` (import, `from os import urandom`, attribute
    use) only in `insbench/suite/_keys.py`; this rule covers `insbench/`,
    `tools/`, `benchmarks/` and `leaderboard/`.
  - The bans on `hash()`, stdlib `random` and `numpy.random` extend to
    `tools/` and `benchmarks/`, and to `leaderboard/` once it exists.
  - No pytest warning filter (in pyproject or in a
    `pytest.mark.filterwarnings` string) names an insbench class.
  - `KNOB_NAMES` is disjoint from the six fixed columns of `list_levels()`,
    whose columns are those six plus `KNOB_NAMES`.
  - Workflows and composite actions: every remote `uses` is pinned to a
    40-hex commit SHA. A key environment is a name containing `suite` or an
    expression (`${{`). A workflow with one uses no `pull_request_target`, no
    `actions/cache*`, no setup-python cache, sets `enable-cache: false` on
    `astral-sh/setup-uv` explicitly, and checks out no pull-request ref.
- **Rationale:** these are the static half of the key custody of D-165 and
  D-186; the runtime half is the workflow design of spec §14.9.

## D-190 · 2026-12-17 · CI in the private phase

Implements D-185.

- **Decision:**
  - `ci.yml`: `lint`; `test` (ubuntu-24.04 × Python 3.11–3.14, parquet on
    3.14); `core-only`; `minimum-versions` (Linux only); `golden` (six cells,
    core dependencies, `tests/golden`, `tests/test_rng.py`,
    `tests/test_frozen.py`); `golden-numpy` (ubuntu-24.04, Python 3.13,
    numpy 2.2, 2.3 and 2.4); `test-os` (macos-15 and windows-2025 × Python
    3.11 lowest-direct and 3.14 highest), which does not run on pull
    requests while the repository is private. The `docs` and `package`
    jobs come with package REL.
  - Every remote action pinned by SHA (checkout `3d3c42e5…` = v7.0.1,
    setup-uv `c18668ad…` = v10.2.0); fixed runner labels; a timeout on
    every job (15/60/45/60/30/30/90 min, *(prov.)*); `persist-credentials:
    false` on every checkout; `contents: read`.
  - `nightly.yml` becomes the weekly workflow (cron `17 3 * * 1`) with the
    same four jobs on ubuntu-24.04 until REL rewrites it (§14.13.3).
- **Rationale:** the minutes of D-185 on a private repository; the full
  matrix returns when the repository is public (rc1).

## D-191 · 2026-12-17 · Reserved worlds in the tools and the property tests

Amended by D-217 (2026-12-22): the protocol mode for the worlds 4000–4019 is
gone; every tool refuses the three ranges, and only `family_risk.py confirm`
builds 10000–10999.

Implements D-157.

- **Decision:** `benchmarks/score_table.py`, `learning_curves.py`,
  `drift_table.py` and `realism.py` refuse `dgp_seed` and `seed` in
  4000–4019, 5000–5019 and 10000–10999 in every mode, besides the earlier
  acceptance worlds; `level4_tuning.py` already accepts 0–99 only. The
  property tests draw `dgp_seed` without the reserved ranges: the ranges
  live in `tests/_seeds.py` (`RESERVED_SEEDS`, `DGP_SEEDS`), used by
  `tests/test_properties.py`, `tests/test_world.py` and
  `tests/test_severity_world.py` (the last two drew from all of
  [0, 2^128)). WIDE-T opens a protocol mode for its own registered worlds.
- **Rationale:** a reserved world is built only by its registered test
  (spec §14.14.1).

## D-192 · 2026-12-17 · mypy on tools, docs extra, pyyaml

- **Decision:** mypy (strict) checks `tools/` as well as `insbench/`. The
  extra `docs` holds `mkdocs-material>=9.8.3` and
  `mkdocstrings[python]>=1.0.8`; `pyyaml>=6.0.5` joins `dev` (the workflow
  hygiene tests parse YAML). Versions as on PyPI on 2026-12-17.
- **Rationale:** DF §2.4.3; no core dependency is added.

## D-193 · 2026-12-17 · The frozen card under schema 5

Amended by D-217 (2026-12-22): card schema 5 is gone, and
`tests/test_frozen.py` compares the cards of 0.4 as they are written (D-226).

- **Decision:** when the knob `world_structure` and card schema 5 arrive
  (packages WIDE-A and CARD5, in one commit), `tests/test_frozen.py`
  compares the card after mapping it back to schema 4: it drops
  `knobs.world_structure` when its value is `"narrow"` and sets
  `schema_version` to 4. The manifest itself is not rewritten. The card's
  floats keep one float digest per card (the D-161 definition); a change
  in a world parameter also changes `truth/*`, which are checked per
  column.
- **Alternatives:** rewrite the card entries with `--new-major` (weakens
  W1); one float digest per top-level key (stronger, not needed while the
  truth columns are recorded).
- **Rationale:** W1 stays strict, and the layout change of schema 5 is the
  only intended difference.

## D-194 · 2026-12-17 · Spurious floating-point warnings of Accelerate under numpy 2.1 and 2.2

- **Decision:** the local check L1 (Python 3.11, lowest-direct, macOS
  arm64) failed with 78 failures and 39 errors, all from spurious
  "divide by zero / overflow / invalid value encountered in matmul"
  warnings that the Apple Accelerate builds of numpy 2.1 and 2.2 raise on
  finite inputs (reproduced outside insbench; absent from 2.3 on); the
  golden and stream tests pass. The numpy floor stays at 2.1. The
  library sites that trigger it (`baselines/gamma.py` lines 247 and 435,
  `baselines/_sparse.py` line 932) compute their products under
  `np.errstate` for these flags, and the test suite ignores these three
  messages for matmul only on macOS with numpy < 2.3 (a conditional
  filter in `tests/conftest.py`). Owned by package REL, which owns the
  `test-os` cell that would show it; checked again with the kept L1
  environment.
- **Alternatives:** raise the floor to numpy 2.3 (narrows the supported
  range of invariant 1 and lifts the scipy floor); leave it (the macOS
  minimum-versions cell stays red).
- **Rationale:** the warnings carry no information about the data, and a
  products-only suppression keeps the supported range; if the fix turns
  out to hide a real warning, the floor question goes to the owner.
- **Implementation:** by package API in wave 1 rather than REL (the trigger
  sites are baseline files), at seven product sites rather than three; see
  D-196.

## D-195 · 2026-12-17 · The wide family as implemented

Amended by D-217 (2026-12-22): the code of this entry was removed; it is at
commit ff91df2.

Implements D-171 and D-172 (package WIDE-A).

- **Decision:**
  - Draw counts under `"wide"`: every v0.4 world stream is read draw for
    draw as in the narrow world, except `inter/pairs` and
    `sev_inter/pairs` (not read) and the term streams `inter/term_<kk>`
    and `sev_inter/term_<kk>`, whose standard normals follow the
    categorical factors of the pair the wide selection picked (spec §14.2.2
    amended). The tests check every other stream draw for draw and each term
    stream against the v0.4 layout of its own pair.
  - The magnitude of a numeric `lin` feature: `uniform(0.0, 1.0)` equals
    `random()` bit for bit, which is what the wide path relies on; v0.4's
    `uniform(0.3, 1.0)` and `0.3 + 0.7·random()` differ by up to one ulp on
    arm64 (6 of 18 cases, dgp_seed 0–2; numpy uses a fused multiply-add
    there), so the test checks that mapping within one ulp. No library
    change.
  - Card parameter names of the monotone shape families: `power` (convex,
    concave), `centre` and `width` (sigmoid), `start` (hinge), `end` (cap),
    none (anchor); the valley keeps `tau`, `onset`, `power`, `rise`
    (`shapes.PARAMETERS`; `AnchorSpec` refuses other names).
  - Step B (behind `_WIDE_FORMS`): a threshold or hump factor also records
    its location and the mean and sd of h(v) on R, so that
    `World.from_dict` rebuilds the world from the card alone; spec §14.2.6
    gains these keys if step B is adopted. `_FORM_EDGES = (0.4, 0.7)` is
    written out (0.4 + 0.3 ≠ 0.7 in floating point) and a test ties it to
    `FORM_PROBABILITIES` within 1e-12.
  - A wide `inter` component whose terms are all categorical × categorical
    (3 of the 35 pairs) has `basis` of shape (n, 0); narrow whitelists
    always hold a numeric factor, so no data change.
  - Structure consistency: `World`, `SeverityWorld` and the drift world
    refuse components drawn by the other family, and a wide world refuses a
    drift world whose structure differs from its own, so a hand-edited card
    fails at load.
- **Measured** (shared laptop): the four new test modules 245 tests in about
  16 s; the margin of the candidate rule on dgp_seed 0–199 is 5.2e-4 at
  least (slow test, 59 s); `build_world` narrow/wide at levels 0–4 about
  0.2–1.3 s, no systematic difference (one run each).
- **Rationale:** the spec's wording assumed one draw layout for every pair;
  the code follows §5.4, which is what the narrow family already does.

## D-196 · 2026-12-17 · D-194 as implemented

- **Decision:** products in the baselines go through
  `insbench.baselines._base.quiet_matmul(a, b)`: `a @ b` under
  `np.errstate(divide, over, invalid = "ignore")`; only when the product is
  not finite is it recomputed under the caller's error state, so a real
  overflow or invalid operation warns as a plain product would, and the
  value is that of `a @ b` bit for bit. `fit_gamma`'s `np.exp(exog @
  estimate)` runs under the same error state, because a non-finite
  estimate raises `RuntimeError` there. Sites (each fix uncovered the next
  one in the same test): `gamma.newton_gamma` (initial product, gradient,
  Newton shift), `gamma.clustered_covariance`, `gamma.fit_gamma`,
  `_sparse._weighted_gram`, `_sparse._robust_covariance`.
  `tests/conftest.py` ignores the three matmul messages only when
  `sys.platform == "darwin"` and numpy < 2.3. A test checks that
  `quiet_matmul` hides the flags of a finite product only.
- **Verified** with Python 3.11.17 and the lowest direct versions (numpy
  2.1.0 with Accelerate, scipy 1.14.1, pandas 2.2.3, statsmodels 0.14.4,
  lightgbm 4.5.0): the 117 failing ids of L1, `tests/golden` and
  `tests/test_rng.py`, 379 passed. The numpy floor is unchanged.
- **Alternatives:** wrapping only the three named lines (the next product
  then fails the same test); a global error state in the tests (hides real
  warnings).

## D-197 · 2026-12-17 · Public interface details

Implements D-175 and spec §14.10 (package API).

- **Decision:**
  - The unlabelled-data error has one source,
    `insbench.task.unlabelled_error(subject)`, with `claim_counts(data,
    subject)` for typed readers and `baselines._base.check_training_data` as
    the first check of every `fit`.
  - The API snapshot (`tests/api/public_api.json`, `python -m
    tests.test_public_api --write`): annotations as written in the module
    (`npt.NDArray[np.int64] | None`); covered constructors recorded under
    the class path; an extra key `properties` per class (name → getter
    annotation); `cli.program` for the options of the program itself; the
    members that §14.10.3 marks "not covered" are left out; the card
    fields `schema_version`, `data_license` and `disclaimer` recorded as
    class attributes. The 1.0 compatibility rule also reports a removed
    member, a changed property annotation, changed equality, lost
    hashability, a removed stable command and old card schemas no longer
    readable; a parameter without a default may gain one.
  - `tests/test_deprecation.py`: the deprecation table of
    `docs/stability.md` equals the registry; each registry entry needs a call
    recipe that warns with the exact text and still works;
    `test_nothing_is_deprecated_at_1_0` goes with the first deprecation.
- **Rationale:** the snapshot must record everything the compatibility
  rule of §14.10.5 compares.

## D-198 · 2026-12-17 · Keyed streams as implemented

Implements D-160 and spec §14.5.5 (package KEYED).

- **Decision:**
  - `KeyedSeed` is `@typing.final` and its `__init_subclass__` raises
    `TypeError`, so `type(x) is KeyedSeed` and `isinstance` agree (a
    subclass would otherwise pass `check_seed` as a plain `int` and get
    plain streams). `world_stream` tests for a `KeyedSeed` before any
    validation, so an out-of-range keyed seed also gets the `TypeError`.
  - `sample_stream` calls `check_seed` before `spawn_key`, the order of
    v0.4 (spec §14.5.5 amended), so a plain seed runs exactly the v0.4
    code.
  - The golden case `keyed_streams` (`tests/golden/data/keyed_streams.json`,
    spec amended): the first 16 raw words of every sample root and of
    `features/density` and `corruption/errors/fuel` under three keyed
    seeds; an addition, no other golden file changes.
  - The rule "no cache or mapping keyed by a seed" is kept by a static AST
    scan of the package (`tests/test_rng.py`): `cache`/`lru_cache` on a
    function with a seed parameter, and a seed-named value used as a key or
    a membership operand. It must find at least nine memoised functions,
    so it cannot pass vacuously. A seed under another name is not detected.
  - `Task.__repr__` prints `seed=<keyed>` (lead, after the package).
- **Rationale:** exact checks of the spec, and the v0.4 path untouched for
  plain seeds.

## D-199 · 2026-12-17 · Which commit each release gate must be green on

- **Decision:** the tag of 1.0.0 goes on the manifest commit X+1 (D-164).
  G1, G2, G3 and G6 (`ci.yml`) and G5 (the suite workflows) must be green
  on X+1: the run of the push of X+1 to `main`, or a dispatch while `main`
  is at X+1. G4 and G7 (weekly) may run on X+1 or on X, because X..X+1
  changes only the suite manifest and `CHANGELOG.md` (rule M1). Runs on
  `stage/v1.0` or on a release candidate are progress, not gate evidence.
  The record names each run with its head commit.
- **Alternatives:** the head of `main` (that is the record commit, which T3
  and T4 refuse); G4 on X+1 only (one more weekly run before the tag).

## D-200 · 2026-12-17 · `tools/` ships in the sdist

- **Decision:** D-188 holds over the first draft of spec §14.13.6:
  `tests/test_frozen.py` loads `tools/frozen_manifest.py`, so the sdist
  ships `tools/` and check D5 does not forbid it (spec amended). D5 accepts
  the `.gitignore` that hatchling writes into the sdist; D1 ignores the
  `.gitignore` that `uv build` writes into its output directory.

## D-201 · 2026-12-17 · Release tooling details

Amended by D-217 (2026-12-22): the weekly job `wide` is gone.

- **Decision:**
  - `PRE_1_0_HISTORY_SHA256` and `PUBLIC_API_1_0_0_SHA256` in
    `tools/release_check.py` are SHA-256 of the text with CRLF turned into
    LF. While a constant is `None` its check fails and prints the hash it
    found; `PUBLIC_API_1_0_0_SHA256` stays `None` exactly while
    `tests/api/public_api_1.0.0.json` is absent.
  - The weekly job `wide` treats pytest exit status 5 (no test selected,
    before `tests/test_acceptance_wide.py` exists) as a warning, and a run
    with that warning is no evidence for G4 after the registration of
    D-174.
  - `ci.yml` and `release.yml`: the `docs` job builds the leaderboard page
    only once `leaderboard/build_site.py` exists; the wheel smoke test runs
    outside the checkout and asserts where insbench is imported from; every
    `setup-uv` of `release.yml` has `enable-cache: false`; twine pinned at
    7.0.0; new pins upload-artifact v7.0.2 `cf430e03…`, download-artifact
    v8.0.2 `9000827c…`, pypa/gh-action-pypi-publish v1.14.3 (commit
    `7245906f…`), all verified with read-only `gh api` calls.
  - zizmor (auditor persona) findings left: five template-injection notes on
    `${{ matrix.* }}` literals of the same file, and concurrency limits on
    the weekly workflow (a concurrency group would queue a manual G4 run
    behind a scheduled one).

## D-202 · 2026-12-17 · The practice round and the switch `LEADERBOARD_ENABLED`

Amended by D-236 (2026-12-22): the switch is set in runbook step 13 and the round
is step 14; both come after rc1.

- **Decision:** O7 asked that the leaderboard stay switched off until the
  owner confirms. The leaderboard of `suite-2027.1` stays off until runbook
  step 25. The practice round of runbook step 13 (for X10) is the owner's
  own action and sets `LEADERBOARD_ENABLED=true` with `LEADERBOARD_SUITE`
  and `LEADERBOARD_ENV` naming `suite-practice`; step 25 switches it off,
  changes suite and environment, scores the reference rows, checks that no
  `family_informative` mark is null, and switches it on. Spec §14 preamble,
  §14.8 and §14.12.8 amended.
- **Alternatives:** a second switch for the practice suite (more workflow
  logic for the same owner action).

## D-203 · 2026-12-17 · Community files

- **Decision:** `SECURITY.md` has two report classes (software
  vulnerabilities, benchmark integrity) and one channel, GitHub's private
  vulnerability reporting; until it is available (private repository) an
  issue without details. A compromised key leads to retirement with the
  date of the leak (spec §14.5.7). `CODE_OF_CONDUCT.md` is in the project's
  own words (no CC-BY text, invariant 6) with the same channel.
  `CITATION.cff`: authors "The insbench contributors" (D-002), MIT, no url
  until Pages exists and no release date until the release pull request.
  `CODEOWNERS` names only the owner's public handle; `/leaderboard/submissions/`
  has no owner. Dependabot covers only the pinned actions (weekly, 7-day
  cooldown), because Python lower bounds are deliberate. Issue forms: bug,
  reproducibility, leaderboard dispute; blank issues disabled.
- **Rationale:** no personal data in the repository; reports never in public
  first.

## D-204 · 2026-12-17 · Documentation site and its tests

Amended by D-230 (2026-12-22): the allow-lists `MISSING_EXAMPLES` and `INTERNAL_REFERENCES` are gone.

Implements D-180 (package DOCS).

- **Decision:**
  - `mkdocs.yml` at the root, material theme without web fonts or remote
    scripts, mkdocstrings (numpy docstrings, no source, private names
    filtered, inherited members shown), GitHub-style heading slugs so that
    links work on GitHub and on the site; `exclude_docs` holds the overview
    and `paper/`; a page outside the nav fails the strict build, generated
    pages are listed under `not_in_nav`. Formulas stay TeX source until the
    final DOCS decides on a vendored MathJax.
  - `tests/test_docs.py`: the strict build (skipped without the `docs`
    extra, naming the install command); the fenced `pycon` blocks run with
    `doctest.DocTestParser`, one session per page; README links resolve
    inside the repository (inline, reference, autolinks, bare URLs and HTML
    links); every stable public object has an Examples section, with the
    exact allow-list `MISSING_EXAMPLES` (41 entries) for package DOCSTR;
    references from public docstrings into internal modules are listed;
    the limitations page names every frozen, deferred and post-1.0 row of
    §14.12.2; the calibration statuses; one `:::` directive per exported
    name; a static check of `pages.yml`.

## D-205 · 2026-12-17 · `pages.yml` beyond the letter of spec §14.9.9

- **Decision:** the build job checks out the event's ref (main for push and
  `workflow_run`; a dispatch from another branch builds it and the deploy
  is skipped by its guard); `build_site` runs only once
  `leaderboard/build_site.py` exists; the skip step runs only on
  `workflow_run`; the ledger head is read with `git rev-parse --verify -q
  HEAD`, which prints nothing in the empty checkout left when the ledger
  branch does not exist yet (plain `rev-parse HEAD` prints `HEAD`); Python
  3.14 through setup-uv without cache; timeouts 20 and 10 min *(prov.)*;
  pins checkout v7.0.1, setup-uv v10.2.0, upload-pages-artifact v5.0.1
  `184611a9…`, deploy-pages v5.0.1 `368f8252…`. Spec §14.9.9 amended.

## D-206 · 2026-12-17 · Calibration statuses

Implements D-177 and O6.

- **Decision:** every status cell of `docs/calibration.md` except one
  pointer row is `sourced` (2), `frozen, no source` (74: 64 formerly
  provisional and 10 formerly "needs source", the current generator value
  being the frozen one) or `not calibrated` (3); qualifiers after a
  semicolon are kept (for example `frozen, no source; tuned (D-140)`). A
  sourced replacement needs a new major version and a new suite. No number
  and no source changed (all numerals and URLs compared with HEAD).

## D-207 · 2026-12-17 · The draft preprint and its checks

Amended by D-217 (2026-12-22): the tables of the wide family are not in the
paper, and the table `family_risk` is filled by package CLOSE.

Implements D-180 (package PAPER).

- **Decision:**
  - `docs/paper/paper.md` (pandoc Markdown, citations `[@key]`),
    `references.bib`, `tables/<name>.md` (generated, none yet) and a README
    with the build command; build outputs are not committed.
  - Each bibliography entry carries the field `verified = {date: what was
    read and what it confirmed}` (not `note`, which styles print); 37
    references, each checked on 2026-12-17.
  - Every decimal, percentage and "n of m" count of the prose sits in a span
    `[text]{.measured src=...}` or `{.fixed src=...}` whose text appears
    verbatim in the named spec section, decision or generated table;
    integers, section numbers and versions are exempt.
  - Tables that later runs produce are comment-delimited blocks naming their
    producer (BASE, WIDE-T, LB); once the file exists the block must equal
    it.
  - A must-not-claim list of regular expressions (leaderboard open or with
    participants, released or on PyPI, unbreakable hidden worlds, realism
    beyond the calibration sources, unmeasured results), each with a
    sentence it must catch and one it must pass; extended, never weakened.
  - The authors line is a placeholder for the owner; no e-mail address.
    `docs/paper` is excluded from the site and the sdist.
- **Alternatives:** the `note` field; a test that runs pandoc (a CI
  dependency); checking numbers by review only.

## D-208 · 2026-12-17 · CHANGELOG for 1.0

- **Decision** (DF §2.4.2): `[Unreleased]` holds only the changes of the
  stage v1.0 against 9b877de; the record of 0.1.0.dev0 to 0.4.0.dev0 moved
  verbatim, its four headings one level deeper, into "Development history
  before 1.0 (versions 0.1.0.dev0 to 0.4.0.dev0, never released)" at the
  end, pinned by `PRE_1_0_HISTORY_SHA256`. The release pull request renames
  `[Unreleased]` to `[1.0.0] - <date>` and writes its summary. The
  classifier is `Development Status :: 4 - Beta` from 1.0.0.dev0.
- **Rationale:** the pre-1.0 data-change record (invariant 8) stays in the
  same file, unedited.

## D-209 · 2026-12-17 · Card schema 5 as implemented

Amended by D-217 (2026-12-22): the upgrade from schema 4 to 5 and its fixtures
were removed; the strict readers stay (D-226).

Implements D-178 and spec §14.10.6 (package CARD5).

- **Decision:**
  - `SCHEMA_VERSION` 5, `MIN_READABLE_SCHEMA` 4; `from_dict` and
    `from_json` upgrade a schema-4 card with the pure `_upgrade_4_to_5`
    (on a deep copy; `_UPGRADERS` is a read-only mapping); the constructor
    accepts schema 5 only.
  - The "strict knob set" of the spec is a new constructor check: the knob
    names must be exactly `KNOB_NAMES`, compared as a set, after the
    world/knobs and world/dgp_seed checks, with `ValueError("knobs must be
    the 30 knobs of schema_version 5 (missing: ...; unexpected: ...)")`.
    0.4 had no such check; without it an upgrader that forgot a knob would
    pass silently.
  - The upgrader appends `world_structure = "narrow"` to `world["knobs"]`
    only when that mapping lacks it; a mapping that holds it is left alone
    and the world check reports a contradiction.
  - `dgp_seed` and `seed` must have type exactly `int` (`TypeError
    "<name> must be an int, got <type>"`, `dgp_seed` first): bool, numpy
    integers and every int subclass, `KeyedSeed` included, are refused, so
    `Task.card()` of a hidden task raises. numpy integers were accepted
    before.
  - Fixtures `tests/golden/cards_schema4/schema4_l{0..4}_d0.json`
    (`make_task(level, n_policies=2_000, dgp_seed=0, seed=0).card()`)
    written once by the code of 9b877de from `git archive`; each upgraded
    fixture equals the current card (JSON digest, and exactly on the writing
    platform), and the world rebuilt from it equals the current world.
  - The public-API snapshot changes in `card.schema_version` only.
- **No-go path** (D-174): if the knob is removed before rc1, schema 5, its
  fixtures and tests go with it, and the refusal message needs a case for
  `MIN_READABLE_SCHEMA == SCHEMA_VERSION`.

## D-210 · 2026-12-21 · Local checks L1-L3 repeated after card schema 5

Amended by D-217 (2026-12-22): `tests/test_wide_world.py` was deleted. The list
of modules for X8 is `tests/golden`, `tests/test_rng.py`,
`tests/test_frozen.py`, `tests/test_reproducibility.py`, `tests/test_card.py`
and `tests/suite/test_keyed.py`.

The rerun that spec §14.13.5 requires after CARD5, on `git archive 9352933`
in throwaway environments (run on 2026-12-17).

- **Decision:** the module list of L1-L3 gains
  `tests/test_reproducibility.py`, `tests/test_card.py`,
  `tests/suite/test_keyed.py` and `tests/test_wide_world.py`; X8 uses the
  same list on the rc1 candidate. Nothing is pinned, and `VERIFIED_NUMPY`
  stays (2.1 to 2.5).
- **Result:** every check passes; no golden, frozen-manifest or
  keyed-stream value differs.
  - L1 (Python 3.11.17, lowest-direct, numpy 2.1.0 with Accelerate): golden,
    rng, frozen and reproducibility tests 329 of 329; the whole fast suite
    5372 passed, 160 skipped. The 117 tests that failed in wave 0 pass, which
    confirms D-196 on the full suite.
  - L2 (numpy 2.2.6, 2.3.5, 2.4.6 on arm64, on Python 3.12 with
    `[dev,baselines]` and on Python 3.13 with `[dev]`): 477 of 477 each.
  - L3 (x86-64 under Rosetta 2, Python 3.12, numpy 2.5.5): 477 of 477.
- **Not covered:** Linux, Windows, and the AVX2 and AVX-512 code paths. A
  local check never marks a gate as passed (D-184); G2 still needs CI.

## D-211 · 2026-12-22 · Tools and reading of the tuning criteria for the wide family

Amended by D-217 (2026-12-22): `wide_tuning.py` was removed, and
`family_risk.py` knows one family (D-226).

Implements D-173, D-174 and D-191 (package WIDE-T, part 1). Written and
committed before pass 1 of spec §14.2.11 starts; the readings below do not
change afterwards (invariant 9).

- **Reading of step 1c.** `wide_tuning.py summary` judges a level criterion
  as its own tuning rule measures it:
  - levels 0-2: §9 on worlds 0-99 (ceilings) and 0-19 (Score and Wald p of
    `PoissonGLM`);
  - level 3: the hc-share rule of D-098, the L3.2 gap of at least 0.01, and
    L3.1 in at least 18 of 20 worlds;
  - drift: the sign criterion, both proxies at least 0.02 on worlds 0-99, and
    every margin at least 4 noise sd (noise: `dgp_seed` 0, seeds 1-20);
  - level 4, which covers the cell L4T: the verdicts of `level4_tuning.py`
    for **candidate 7**, the level-4 preset (D-140), on both split kinds, and
    Oracle Score 1. Candidate 0 is where the tuning of D-140 started; the
    first version of the tools judged it by mistake, and the review found it
    before any pass.
  - the checks that §9, §10.10, §12.12 and §13.12 define on 1,000,000
    policies run at that size on worlds 0-19 with seed 0 (`wide_tuning.py
    criteria`): claim frequency within 2 %, mean severity within 5 % at
    levels 0-2 in the three settings of §10.10, severity Wald p at least
    0.001 at level 0 (D-179).
  - The Null Score of §9 and §10.10 is a check, not a criterion: it is read
    by hand from the `score_table.py` files.
- **Verdicts.** `holds` only when every world asked for is measured, `FAILS`
  as soon as the measured worlds decide it, otherwise `open`. An open
  criterion leaves the level open. The narrow family itself passes the 4-sd
  rules only narrowly (4.02 and 4.2 sd: spec §13.10, D-107), so a wide level
  can fail one by noise; that is accepted and not a reason to change a rule.
- **Step B.** Its second condition is measured with `wide_tuning.py forms`,
  only if the first condition holds.
- **S_ref(L, s).** Only `score_table.py` lines with sample seed 0 and no
  override besides `world_structure` count. For L4T it is the same maximum
  over the out-of-time Scores of the L4.1 fits. A failed fit counts as Score
  0; a missing world or baseline is a gap, and then R-FR1 and R-FR2 are not
  judged.
- **FR2 model.** A Newton step that increases the objective is halved, at
  most 30 times; at level 4 the missing indicators join the additive columns
  of the fit, but not the design on which the dictionary is residualised.
- **Entry that opens the family worlds.** `confirm` and `mark` need an entry
  with a number of at least 210, the word "registration" or "registered" in
  its heading, and a mention of D-174. This entry does not open them.
- **Runs.** Each pass has its own directory and runs from a `git archive` of
  one commit, so that work on the repository cannot change the code of a
  pass. One process per command.
- **Seen before pass 1.** Rehearsals at small size, and at full size on worlds
  0 and 1, showed some FR1 and FR2 values and a step-B difference near its
  limit. No constant of §14.2.10 was changed before or after; the digest of
  the constants is `119f71526ad2`. For "after the first measurement" in
  D-173, these constants are those of the first measurement.

## D-212 · 2026-12-22 · The suite library as implemented

Implements D-158 to D-164 and D-187 (package SUITE-A; spec §14.4-§14.6).

- **Definitions.** `load_definition` and `get_suite` share one validator,
  which reports the first broken rule as `definition of <suite>: <problem>`.
  It does not check the range of `level` or the values of `overrides`: they
  fail when a task is built, so `list_suites` and `get_suite` work at any
  version. `TaskSpec` and `SuiteDefinition` can be hashed, pickled and copied
  (a process pool over the tasks of a suite needs it).
- **Building.** `_build.build_suite` holds every check and the all-or-nothing
  write of the command `build`; the command only parses, reports and maps
  errors to exit statuses. A failed rename restores every entry. The refusal
  of D-164 raises if the packaged manifest breaks a rule, instead of treating
  it as absent. `clean_policies` is written exactly in the cells with data
  defects (L4, L4T).
- **Reading.** Every reader raises `ValueError` for any content. A gzip file
  or ZIP member may unpack to at most max(16 MiB, 64 times its compressed
  size); the largest ratio in the practice suites is 6.99. `extract_archive`
  needs the paths and sizes of the manifest, and `download` stops at the first
  byte beyond the expected size and follows redirects to https only.
- **Verification.** Everything that can be refused is refused before the
  first task. Unlisted `.zip` and `.npz` files and unlisted task folders at
  the top level are reported (kind `rows`); other entries are the user's own.
  Mode `full` with `tasks=None` compares the files of every task and rebuilds
  those that it can; the draft left the hidden files out of the strictest
  mode.
- **Practice suites.** Both manifests are committed with status `complete`,
  built on macOS arm64 with numpy 2.5.3. Tests compare a build with them by
  digest, never by bytes, and check S8 of `tools/release_check.py` leaves
  practice suites out: they are built at every version, so there is no builder
  commit to compare. All 12 hidden tasks build at `world_attempt` 0. Cost
  of one build: suite-tiny 9.8 s and 0.70 GB, suite-practice 67 s and 1.07 GB.

## D-213 · 2026-12-22 · What a hidden task may show, and which manifest is trusted

Found by the security review of package SUITE-A; amends spec §14.5.5,
§14.5.7 and §14.6.4-§14.6.8. The published hidden files themselves showed no
leak beyond the residuals of spec §14.5.8. No key exists yet, so nothing was
exposed.

- **Repr of a hidden task.** `repr(Task)` with a keyed seed is one line with
  `dgp_seed=<hidden>, seed=<keyed>`. Before, it printed `dgp_seed`, from which
  the reviewer recomputed the truth of every published test row exactly, and
  the claim total, which gave the number of test claims. `repr(BuiltTask)`
  names the suite and the task; `repr(TruthTable)` gives the row count.
- **Failures.** Every step that handles unpublished values of a hidden task
  reports `RuntimeError("task <label>: <class>")` without the original
  exception, also not in `__context__`. `SuiteMismatch` passes, because its
  text holds names only. A traceback that prints local variables would still
  show the keys, so the workflows must not use one (package WF).
- **Key arguments.** An argument that looks like a key is never repeated in a
  message.
- **Manifest path.** An explicit manifest path that does not exist is an
  error. The draft fell through to the manifest of the directory being
  checked, so a typo turned "compare with the trusted manifest" into "compare
  the download with itself".
- **Names in a manifest** that become paths are restricted for every suite; a
  manifest could name `../` paths before.
- **Agreement with the packaged manifest.** When the package holds a complete
  or retired manifest of the suite, `verify` with a manifest found beside the
  files also compares the task commitment, the world attempt and every digest
  of the selected tasks with the packaged one, and reports each difference.
  The data of a suite name never change, so a true manifest cannot differ;
  a forged one, a false "revealed" key included, can. Package CLI implements
  it with the commands.
- **Truth files** are written to a new file and renamed, never through an
  existing file or link.

## D-214 · 2026-12-22 · Submission files and scoring as implemented

Implements D-166 to D-168 (package SUBMIT; spec §14.7, §14.8.1-§14.8.3).

- **Size limit.** `submission.json` may have 131,072 bytes. The 32,768 of the
  draft made a complete entry impossible: its 360 files need 50 KB (measured),
  and at most 93 KB with the longest metadata. The cost of a hostile file at
  the new limit is at most 0.033 s and about 4 MB (measured).
- **Nesting limit.** At most 100 nested arrays and objects: the recursion
  limit of `json.loads` differs between Python 3.11 and 3.14, and the error
  codes must be the same locally and in CI.
- **Order.** Problems are sorted by code and file name, and the 20th ends the
  checks. A file of the wrong size is never read. The full skipping rules are
  in spec §14.7.4.
- **`directory_name`** is a new keyword of `read_submission` for a mapping
  source; without it E105 and E208 are skipped, so the bot always passes it.
- **Truth of the right task.** `score_submission` compares the `policy_id` of
  each truth table with the digest in the manifest. Every task has as many
  test rows, so a mixed-up truth source would otherwise be scored without an
  error.
- **float32 predictions** are compared with the float32 images of the bounds:
  `float32(1e-9)` lies below `1e-9`, and the writer refused a float32 model
  that was clipped at the bound.
- **One world per cell** (practice suites): the spread is 0.0.
- `sketch` and the automatic part of `derived_from` belong to package LB
  (spec §14.9.6), not to SUBMIT as SYNTHESIS §6.4 has it.

## D-215 · 2026-12-22 · Pass 1 of the wide family fails the realism checks; how the repair is chosen

Amended by D-217 (2026-12-22): record only. The constants and the tuning tool
were removed; the numbers are in spec §14.2 and §14.3.7, the code is at commit
ff91df2.

Follows D-173, D-174 and D-211. Written after the realism part of pass 1 and
before the constants of pass 2 are chosen. Pass 2 is the last pass.

- **Pass 1** (constants digest `119f71526ad2`, commit 5556d15, worlds 0-99):
  - R1 fails at every level: 6 to 9 of the nine features exceed the largest
    narrow relativity in more than 5 % of the wide worlds (`vehicle_power` in
    16 %, `region` in 13-14 %, `driver_age` in 8-18 %).
  - R2 fails at level 0 (0.85). R3 fails at level 0 (0.94 for `driver_age`,
    0.88 for `bonus_malus`) and at level 1 (0.71 for `bonus_malus`).
  - Step B: difference 0.0082 against 0.010, not adopted at these constants.
  - No criterion of step 1c that is fully measured has failed; the drift
    noise and the level-4 screen are still running.
- **Cause.** A component has a fixed variance, so when 30 % of the effects
  are switched off the others grow beyond the narrow range; the coefficient
  bound 1.5 and the level scale 2 add to it. `bonus_malus` at level 1 loses
  its range when its smooth shape is inactive.
- **How the constants of pass 2 are chosen.** Trying constants on worlds 0-99
  would be further passes in disguise. A simulation is used instead: the real
  builders with an extra element in the key of every random stream, so that
  no `dgp_seed` of the package, tuning or reserved, is built. It computes the
  quantities of R1-R3 and nothing else: no Score, no FR1, no FR2. The narrow
  bounds are those measured in pass 1. At the constants of pass 1 it gives
  the shares of pass 1 within sampling error.
- **Rule.** Only constants of spec §14.2.10 move. Every simulated share of
  R1-R3 must be at least 0.98 at levels 0-3 (level 4 has the truth features
  of level 3), so that a check on 100 worlds with the limit 0.95 passes with
  a probability of about 0.98 or more. Among the sets that reach this, the one
  that keeps the family widest is taken. If none does, the set that covers
  levels 0 and 2 is taken, and a level that fails leaves the candidates.
- **FR1 and FR2 of pass 1** are not read before the constants of pass 2 are
  committed. The values seen in rehearsals before pass 1 (D-211) play no part.
- **Step B in pass 2.** A pass is step 1 and step 2 with one set of constants
  (spec §14.2.11, step 3), so pass 2 measures the step-B rule again, and all
  verdicts, this one included, are those of the last pass. This gives step B
  a second chance, which is stated here before the result is known.

## D-216 · 2026-12-22 · Constants of pass 2 of the wide family

Amended by D-217 (2026-12-22): record only. The constants and the tuning tool
were removed; the numbers are in spec §14.2 and §14.3.7, the code is at commit
ff91df2.

Applies the rule of D-215, with one addition stated below. Committed before
pass 2 starts and before FR1 and FR2 of pass 1 are read.

- **Pass 1, completed.** Besides the realism checks of D-215 one level
  criterion fails: setting F of the drift criterion needs a margin of 4 noise
  sd and misses it in worlds 2, 9 and 16 at level 0 (smallest 3.1) and in
  world 13 at level 1 (3.65). Every other criterion of levels 0-4 holds.
- **Constants:** `WIDE_ACTIVITY` 0.7 → 0.9, `WIDE_COEFFICIENT_RANGE`
  (0.15, 1.5) → (0.5, 1.0), `LEVEL_SCALE_RANGE` (0.5, 2.0) → (0.5, 1.25),
  `NU_MIN` 0.25 → 0.15. Nothing else moves; the valley band did not need to.
- **Expected shares** (simulation of D-215; smallest over the checks R1-R3):
  0.985 at level 0 (40,000 draws of the linear component), 0.982 at level 2
  and 0.981 at level 3 (1,200 worlds each). Level 1 fails R3 for
  `bonus_malus`: about 0.8 at activity 0.9.
- **Addition to the rule.** D-215 asks for shares of R1-R3 only and overlooks
  that the activity also decides whether a world can be built. W5 (spec
  §14.14) allows no `WorldError` in 1,000 worlds and removes a level that has
  one; levels 1-4 share their shapes, so they would fail together. At
  activity 0.9 with the old floor, 7 of 6,000 simulated worlds had no
  candidate. The chosen set must therefore also build: 0 of 24,000 fail with
  the floor 0.15 (deepest search: between 30 and 39 of 50 candidates).
- **Level 1 is not repaired.** By the letter of D-215 a set that covers levels
  0-3 comes first, and one exists for R1-R3 alone: activity 0.99 and a floor
  of about 0.2. It is not taken, because no floor suits level 1. Failures are
  rare enough only near 0.15 (at 0.18 still 2 of 6,000), while the level-1
  criterion (additive - linear at least 0.08) needs a floor of at least 0.206
  at the smallest ratio of the two seen in pass 1 (0.39). Level 1 is measured
  in pass 2 like the others and is expected to leave the candidate levels;
  its suite cells are then narrow (spec §14.2.11, step 4).
- **Drift.** No constant targets the failed margin. The signal is that of the
  narrow family (smallest frozen-time proxy at level 0: 0.157, narrow 0.160);
  the noise sd, measured on world 0 alone, is larger (0.043 against 0.035).
  It can fail again by chance. That is accepted (D-211), and for level 0 it
  would mean the no-go of spec §14.2.11, step 4.
- **Reuse.** The narrow runs of pass 1 (`models_narrow_*`) stand for pass 2:
  no constant of §14.2.10 enters a narrow world (invariant 1), and one task
  is rerun to confirm it.
- **Scripts** of the simulation are kept with the working notes of the stage,
  not in the repository.

## D-217 · 2026-12-22 · No-go for the wide family: the suite uses the narrow family and the tracks

Extended by D-229 (2026-12-22): "What is lost" looks at FR1 only. By FR2,
measured later on the family of insbench, more is lost at levels 2 to 4. The
decision does not change.

Applies the no-go rule of D-174, step 4 (owner-approved as to the route),
after pass 2, the last pass. Written before any code is removed.

- **Result of pass 2** (constants of D-216, digest `a83a20209428`, commit
  ff91df2, worlds 0-99):

  | Level | Realism R1-R3 | Level criteria | Candidate |
  | --- | --- | --- | --- |
  | 0 | hold | drift F fails: margin below 4 noise sd in world 15 (`PoissonGLM` 3.82, `PoissonGAM` 3.91) | no |
  | 1 | R3 fails for `bonus_malus` (0.90 against 0.95) | additive - linear below 0.08 in worlds 48 and 76 (smallest 0.0755) | no |
  | 2 | hold | hold (15 of 15) | yes |
  | 3 | hold | 12 of 15 hold, 3 not measured | open |
  | 4 | hold | L4.2 fails: the severity `GammaGLM` keeps 4 sd in 3 of 20 worlds (smallest 1.41) | no |

  Step B: difference 0.0043 against 0.010, rejected.
- **Decision.** Levels 0 and 2 are not both candidate levels, so the rule
  applies: the knob `world_structure`, the wide code of spec
  §14.2.2-§14.2.9, `_V10_DEFAULTS` and card schema 5 are removed before
  `1.0.0rc1`. Every cell of `suite-2027.1` is narrow (no overrides). The
  tracks and reference rows of D-170 stay, and so do FR1, FR2 and the mark
  `family-informative`, now decided on the narrow family.
- **It was close at level 0.** One world of twenty misses by 5 %, and the
  noise sd comes from 20 runs, so its own standard error is about 16 %. A
  repetition could pass. It is not repeated: the threshold, the worlds and
  the noise runs were fixed before the run (D-107, D-211), D-216 named this
  case in advance, and a second try after a failure would be a third pass.
  The number was recomputed from the raw records without the summary tool; it
  fails with the population formula of the sd as well (3.92).
- **Not measured.** The noise runs of level 3 and the level-4 screen were
  stopped when level 0 had failed, because they could no longer change the
  outcome. Level 3 therefore has no verdict.
- **What is lost.** Little, by the numbers of pass 2, which had no part in the
  verdict. With the constants that pass the realism checks, FR1 is 0.936 wide
  against 0.914 narrow at level 0, 0.921 against 0.954 at level 1, 0.705
  against 0.733 at level 2, 0.604 against 0.620 at level 3 and 0.621 against
  0.638 at level 4. The widest constants, those of pass 1, lowered FR1 more
  (0.715 at level 0) and failed the realism checks at every level.
- **Reuse of the narrow runs** (D-216): two narrow tasks (levels 0 and 2,
  world 0) were rerun with the code of pass 2 and equal pass 1 in every field
  except the run times.
- **Reserved worlds.** 4000-4019 (W2) were never built and stay reserved. W2
  and W5 lapse with the family. W3 stays, for the narrow family: a separate
  registration entry that names D-174 fixes S_ref and the caps before any
  world of 10000-10999 is built.
- **Record.** The code and the tools of the experiment stay in the history at
  commit ff91df2; spec §14.2 keeps the design in short and the tables of both
  passes.
- **Alternatives:** repeat the noise runs or loosen the 4 sd (invariant 9);
  keep the knob for level 2 alone (D-174 rules it out); a new design with new
  tuning worlds, possible after 1.0 as a new knob value with its own
  registration.

## D-218 · 2026-12-22 · The commands of `insbench suite` and the check of a manifest found beside the files

Implements D-164, D-165, D-175 and the agreement check of D-213 (package CLI;
spec §14.5.7, §14.6.8-§14.6.10, §14.7.6).

- **Agreement of manifests.** `verify` compares a manifest found beside the
  files with the packaged one if that is complete or retired. For each
  selected task a difference of world attempt, task commitment or commitment
  of a revealed task key is one `descriptor` line, and every differing row
  count, column digest and JSON digest is a line of its own kind. The shared
  postcode table is compared in the same way. Equal lines are printed once.
  An explicit manifest is not compared: it is the caller's own choice of
  trust. Alternative: only the first difference per file, as between data and
  manifest; rejected, because an untrue manifest should be shown in full.
- **Content behind true digests.** Sizes and SHA-256 are not compared, because
  compressed bytes depend on the platform. Instead, in the modes that read
  files, a file whose SHA-256 is not the packaged one is read and its content
  compared with the packaged digests; an archive with another SHA-256 must
  hold exactly the files of its tasks, each with the SHA-256 that the manifest
  beside it records. The first version compared the two manifests only. The
  review then swapped two policy ids in a hidden test table, wrote the new
  size and SHA-256 into the manifest beside it, and got 0 mismatches.
  `suite-tiny` is verified in 0.04 s with the packaged bytes and in 0.42 s
  with every file recompressed (measured).
- **README.txt** is not compared with the packaged manifest. It holds no data,
  and its text may change between versions.
- **Keys in arguments.** Before argparse runs, `insbench.cli.main` refuses an
  argument with 32 or more consecutive hexadecimal characters, with a fixed
  text that does not repeat it. Two exceptions: exactly 40 of them after
  `--commit`, `--code-url` or `--paper-url` (a git commit), and a path whose
  hexadecimal part exists on disk, except after `--key-env`. `generate` and
  `levels` are not scanned, so the stable commands behave as before. A new
  output path with such a name is refused. A key cut to 31 characters or
  written with separators is not recognised; `keygen` writes no such form.
  Alternative: rewriting the messages of argparse; rejected, because each of
  its forms would need its own handling.
- **What may be said once a key is loaded.** Everything that can be refused
  without the key is refused before it is read. Afterwards a failure is `task
  <label>: <class>` (with the kind for `SuiteMismatch`) and a warning its
  class only; `score` shows no warning and only the text of E900. The warning
  filters are not changed, so `-W error` still turns a warning into a failure.
- **Truth files and releases.** `truth` refuses an output directory that holds
  a `manifest.json` or a task folder, or lies below a directory with a task
  folder or a suite manifest. The task folder counts, because a build of some
  tasks writes no manifest. When a task fails the gate, a truth file of an
  earlier run for it is deleted, so that no old table can be scored.
- **Generator version.** `truth` and `score` refuse hidden tasks of a suite
  that is not a practice suite if `insbench.__version__` differs from the
  `generator` of the definition (status 2). Spec §14.9.7 asked for it in the
  scoring environment; `score` makes hidden truth too.
- **`fetch` is all or nothing.** It downloads and extracts in a new directory
  inside DIR and moves the entries into place at the end. A failed run leaves
  DIR as it was, and a link in DIR is replaced, never followed.
  `DIR/manifest.json` is written from the manifest that the files were checked
  against; a manifest cannot record its own digest. `truth` is different:
  Ctrl-C keeps the tables already written.
- **Open-only manifests.** `check-submission`, `finalize` and `score` refuse
  one (status 2) and name `--suite-dir` of the fetched suite. `pack` does so
  only when it meets a file of a task that the manifest does not list.
- **Not tested:** a download over https, Windows and Linux. Other compressed
  bytes were made by compressing the files again on the same machine.

## D-219 · 2026-12-22 · Ledger, quotas and result records as implemented

Implements D-167 to D-170 (package LB, part 1; spec §14.8.5,
§14.9.3-§14.9.6).

- **Strict readers.** Every reader accepts only the canonical form of a file
  and the exact set of keys. The files of `main` (rules, amendments) may have
  CRLF line ends, because git on Windows may check them out so. Reason: a file
  that the bot did not write is refused before anything is scored.
- **Second attempt of a run.** The name of an event file holds `<run_id>` for
  attempt 1 and `<run_id>.<run_attempt>` from attempt 2 on, and a `void` event
  cancels only the reservation of the same pull request, head commit, run and
  attempt. Reason: GitHub keeps the run id when a run is started again. With
  the names of the draft the second `reserved` file would meet an existing
  path and be refused; with matching by run id alone, the void of attempt 1
  would free the slot of a scored attempt 2. Alternative: the attempt in every
  name; rejected, because it changes the documented name of the normal case.
- **Appending.** `ledger.append` makes the commit in the object database, so
  no index, filter or hook of the checkout takes part. It checks new files
  against their schemas and paths, refuses an existing path, and refuses a
  directory that is not the clean top level of its own repository on the
  ledger branch: it cannot push from a checkout of `main`. After the last of
  three attempts it reads the branch once more, because a push may arrive
  although its answer is lost. The output of git is never repeated in a
  message.
- **Missing revisions.** The readers and `verify_ledger` refuse a submission
  whose revisions are not 1, 2, ..., K. A MAC per file cannot show a deleted
  file. The deletion of every revision of a submission is not detected.
  `verify_ledger` has one text for every failure.
- **Window edges and dates.** An event counts while less than D × 86,400 s
  have passed; at exactly that age it has left. The date in E501 and E503 is
  the day on which the count falls below the limit; that is not the day on
  which the oldest event leaves when more events than the limit are in the
  window. Rejections in the modes `reference` and `rescore` do not count for
  E503.
- **Record.** `submission` holds the key `suite`, as `submission.json` does,
  and it must equal the `suite` of the record; the example of the spec lacked
  it. A rescore keeps `kind` and `derived_auto` of the revision that it
  replaces. Computed again, an original would name its later copies.
- **Amendments.** `note` (1 to 500 characters in one line) and `issue` (the
  URL of a GitHub issue) are required for every action. `date` equals the date
  of the file name, so there is at most one amendment per result and day.
- **Comments.** `deferred` and `void` print `<code> <message>`, as `rejected`
  does.
- **Rules files** exist for `suite-2027.1` and `suite-practice`. `suite-tiny`
  is used by the rehearsal only, which derives its rules from
  `suite-practice` (D-222).

## D-220 · 2026-12-22 · The scoring run and its access to GitHub as implemented

Implements D-168 (package LB, part 2, and the fixes after two reviews; spec
§14.9.1, §14.9.2, §14.9.6, §14.9.8). The order of the queue, the number of
candidates per account, the threshold of the sketches and a rescore with
unreadable entries are not decided here.

- **Outages reject nobody.** E499 is terminal for a head commit, so a failure
  that concerns every pull request must not produce it.
  `ForgeUnavailableError` covers no answer, HTTP 401, 403 and 429, a 5xx while
  the repository itself does not answer either, a missing
  `submission-check.yml`, and a `git fetch` that fails while `git ls-remote`
  fails too. `plan`, `validate` and `reserve` stop there, and the pull
  requests that are left wait without an event.
- **Faults of the runner or the ledger reject nobody.** `validate` exits 1
  when disk or memory runs out, when an open task cannot be rebuilt or when a
  result file of the ledger is damaged. E499 is for faults of one pull
  request. A deleted author is one of them: GitHub shows the account `ghost`,
  whose age says nothing about the submitter.
- **The ledger checkout must be the head of `leaderboard-data`.** The checkout
  steps have `continue-on-error`, so a failed one would look like an empty
  ledger and open every quota. `plan`, `reserve` and `record` compare it with
  `Forge.branch_head` and exit 1 when they differ. `score` cannot ask GitHub:
  it scores a submission only if its verified checkout holds the reservation
  of this run, or in mode `rescore` the result that is replaced or the open
  reservation that is completed.
- **Variable pair.** `plan` gets `LEADERBOARD_ENV` as `LB_ENV`; the spec asked
  for the check of the pair but passed only the suite.
- **One head commit.** `plan` reads a pull request again after its list of
  changed files and requires the same head. Before, the rules on changed files
  could be applied to another commit than the one that is scored (found in
  review, with 501 files outside the submission).
- **Submissions that conflict in one run.** A copy is recognised against
  results only. A valid candidate with the submission id of an earlier
  candidate of the same run, with identical files, or with files that agree
  with those of another account's earlier candidate therefore names that pull
  request in `after`. `reserve` leaves it to the next run if a pull request in
  `after` was reserved in this run or itself waits for one that was; otherwise
  it is reserved now. In the first version it waited in every case, and an
  older pull request that fell away between two jobs in every run held back a
  newer one for ever.
- **A pull request that the bot closed is not forgotten.** The state that is
  read after a close counts, and a failed close is tried a second time. A pull
  request that `reserve` closed, did not reserve and could not open again is
  listed as `released` in `reserved.json`; `record` opens it whatever its head
  is and names a failure in the job summary. If `reserved.json` is missing,
  `record` reopens a valid submission without a reservation that is closed at
  the validated head. It cannot tell whether the bot or the author closed it.
- **Reservations are read from the ledger**, not from the answer of `reserve`,
  so a push whose answer was lost is found. A result must agree with its
  decision in suite, kind, revision, id, account, pull request, head, files,
  run and attempt, and its path must be free; otherwise the reservation is
  void. Recording a run twice changes nothing.
- **Open reservations.** A head commit whose reservation has no outcome is not
  decided again by a sweep. `plan` names it on stderr, and a maintainer
  completes it with mode `rescore` and its number. Entries reserved after it
  are not compared for `derived_auto`.
- **Lost download of the results.** If the job `score` succeeded and only the
  download of its results fails, the job `record` has to fail and leave the
  reservations open; `void` would score a submission without debiting a slot.
  This is a rule for the workflow (`continue-on-error: ${{ needs.score.result
  != 'success' }}`, package WF); `record` itself treats a missing result as
  void.
- **Both reasons of E504** are examined and go into one comment; the event has
  the code once. A new account often meets both, and the second was never told.
- **Bounds.** `plan` reads at most one changed file more than the limit of
  E103, looks up the jobs of at most 5 runs per head repository and actor, and
  leaves 300 requests of the hour (prov.) to the later jobs. The head of a
  branch is read with git when the REST interface refuses. A fetch writes at
  most 128 MiB (prov.), a listing has at most 1 MiB. The bounds are tested
  with local stand-ins, not measured against GitHub.
- **Files of 204,800 bytes or more** are not transferred, so E302 and E201
  give their size as `at least 204800 bytes`.
- **`truth` and `score` run sealed.** Standard output and error go to the null
  device except for the fixed lines, warnings are errors, and every exception
  becomes a fixed line. `truth` removes the key from the environment after it
  has read it and deletes its directory after a failure.
- **The job token** goes to GitHub only: redirects are refused, further pages
  are read on the API host, and git gets the token through `GIT_CONFIG_*`
  variables, not as an argument. A read is tried three times, a write once.
- **Not verified:** the behaviour of GitHub itself. The fixtures of the tests
  are written by hand from the documented format. The practice round has to
  show it before the switch is turned on.

## D-221 · 2026-12-22 · The leaderboard page as implemented

Implements D-169 and D-170 (package LB, part 3; spec §14.8.3, §14.9.5,
§14.9.9).

- **One source for the rows.** Amendments are applied while the rows are made,
  and the page, the CSV and the JSON are written from the same rows, so a
  redaction holds for all three. The numeric account id is never published by
  the site.
- **Rows.** Every entry is in every target table and in every view per cell;
  cells not entered show a dash. The views per cell are folded `<details>`
  blocks. A reference row is a record of kind `reference`. `team` stands
  beside the authors; `description` is only in the CSV and the JSON. The note
  of a `redact` is not shown. Among equal sort keys `scored_at` is that of the
  revision shown.
- **Open columns.** `open`, the gap and its standard error are shown to 0.01.
  The standard error uses `n_worlds` of each cell (8 and 12 in
  `suite-2027.1`) and is left out when a cell has a single world, as in the
  practice suites, where a spread of 0.0 is not a measurement.
- **Escaping beyond the first text of the spec.** Every ASCII punctuation
  character but `.`, `,` and `-` is a character reference, which also covers
  `@`, `:` and `{{ }}` if a Markdown or macro extension is added later.
  Characters that hide or reorder text are spelled out, U+2028 and U+2029
  included. Participant text stands in `<bdi>`, and the search index of the
  site leaves the tables out. A `code_url` or `paper_url` that breaks the
  pattern of spec §14.7.2 is replaced by a fixed text. Alternative: only the
  characters that the spec named.
- **CSV.** The prefix `'` is also set after white space and quotation marks,
  for the full-width forms of `=`, `+`, `-` and `@`, and after `;`, because
  spreadsheets in locales with a decimal comma may split a line there. This
  was not tried with a spreadsheet program.
- **Amendments beside an empty ledger.** With an existing but empty results
  directory and no ledger commit, the amendments are checked for their form
  only; in every other case an amendment of an unknown result is refused.
  Reason: the job `docs` of `ci.yml` builds the page from an empty directory
  beside the amendments of `main`, and the first amendment would make it fail
  for every pull request. A missing amendments directory is always refused,
  because a mistyped path would bring back withdrawn and redacted entries.
- **Links and build time.** The links to pull requests, records and the ledger
  commit need the name of the repository: `GITHUB_REPOSITORY` or the new
  option `--repository`. The build time is `SOURCE_DATE_EPOCH` when set, so a
  build can be repeated byte for byte.

## D-222 · 2026-12-22 · The rehearsal of a scoring round

Implements the rehearsal of D-184 (package LB, part 4; spec §14.9.12).
Amended by D-252 (2026-12-27): two published numbers are left out of the search for secrets.

- **Three runs of the bot, not two.** Run 1 (mode `reference`) scores a row of
  the maintainers; then 25 rejections dated 40 days back are appended to the
  ledger; run 2 is the sweep over all cases; run 3 is the sweep that must
  write nothing. Reason: a near-copy whose original is in the same run waits
  for the next one (D-220), so `derived_auto` can be shown only against an
  entry that is already in the ledger, and stale pull requests need old
  events. The 25 stale pull requests share the head commit of `main`, because
  `plan` decides them from the ledger alone.
- **Its `main` branch** is the working tree's `leaderboard/`, `.github/` and
  `insbench/suite/data/<suite>`, with four differences: `scored_per_utc_day`
  is raised from 3 to 20, because the round scores more entries in a day than
  the rules allow; `suite-tiny` gets the rules of `suite-practice` under its
  own name; a stand-in replaces the lock file if there is none; amendments are
  left out, because they name results that this ledger does not have.
- **Participant.** `PoissonGLM` is fitted without `vehicle_model` and
  `postcode` and on at most the first 40,000 training policies. With these
  columns the fit fails on `suite-tiny` at level 3 (fewer policies with claims
  than coefficients). With all 160,000 training policies of `suite-practice`
  the participant process took 1.9 to 2.4 GB, with the limit 1.13 GB
  (measured). `Null` predicts the hidden tasks and the open tasks of L0 and
  L1.
- **Referee.** A process of its own rebuilds the tasks, evaluates every scored
  entry with `Task.evaluate*` and aggregates without the code of the scoring
  step.
- **Search for secrets.** Truth values are searched by their first 12 digits,
  inside the release by their first 15, and unrounded hidden Scores by their
  first 10, each cut and rounded. The sketch in a published record holds the
  float32 image of a prediction, which agrees with a true value in about 7
  digits, so the record does not trigger the search. A number printed with
  fewer digits is not found. `exposure` is not searched, because most of it is
  published. `leaderboard/practice.key` is exempt only under that name and
  with that content.
- **Result.** Both practice suites pass: 38 pull requests each with the
  expected outcome, and the true values score 1.00 with sd 0.00 in all 18
  hidden target-cell pairs. Run time on the 10-core laptop, shared with tuning
  runs: `suite-tiny` 74 s at a load average of about 5 and 86 s at about 11,
  so not under the 60 s that the spec had assumed; `suite-practice` 234 s at
  about 9. Not measured on an idle machine.
- **What it does not show:** permissions, environments, artifacts, approvals
  and the API of GitHub, which `LocalForge` and local directories replace.
  It is reported as "rehearsed", never as "accepted".

## D-223 · 2026-12-22 · Leaderboard: order of the queue, agreement of files, withdrawal

Amended by D-239 (2026-12-22): the changes and the fifth sentence of a withdrawal are in force.

Decided by the lead after the reviews of wave 3, which played hostile accounts
against the code of D-219 to D-221. Amends D-168 and D-169 and replaces three
statements of D-219 and D-220, named below (spec §14.8.4, §14.8.5, §14.9.2 to
§14.9.9, §14.9.11).

- **Place in the queue.** The place of a pull request is the creation time of
  the first run of "Submission check" that its author made for its present
  head commit from its head repository. A new commit takes a new place.
  Reason: with the order of opening, an old draft that received the public
  files of a waiting pull request was scored first, and the original got E405,
  which is final and counts for E503. The date of a commit is no substitute,
  because its author writes it.
- **The accounts take turns**: the first pull request of every account by
  place, then the second of every account. Reason: one account with 20 older
  pull requests kept an honest one out on three days.
- **Three groups.** Heads with a completed check run come first; of these, the
  heads that were reserved before and ended `void` come behind the others;
  heads without a completed run come last and are never taken (E504). Reason:
  three old pull requests that end every run `void` blocked a fourth for three
  days.
- **Priority inside a run follows the place, not the turn.** A candidate waits
  for one with an earlier place that has the same id, identical files or files
  that agree. This replaces "earlier candidate" in D-220. Between runs there
  is no such priority.
- **E503 first.** `plan` asks for the limit of rejections before it lists the
  files of a pull request, and the rejections of the same run count. Without a
  check run of the author there is no event, because nothing else shows that
  the pull request is a submission. Reason: 25 pushed heads with E401 faults
  gave 25 events and comments and never E503. `validate` still rejects after
  `plan` has chosen, so one run can take an account beyond 10.
- **Deferral events.** A `deferred` event is written unless the last event of
  the head is a deferral with the same codes; the comment stays once per head
  and code. Reason: a short E504 followed by a wait for E501 made the pull
  request stale after 30 days.
- **Order of `record`.** Pull requests that the run closed (scored, void,
  unfinished, released) are commented and reopened before the others. Reason:
  rejections that came first could use up GitHub's limit on comments.
- **Listing of check runs.** One listing of all runs of the workflow serves
  the whole queue when it has no more pages than there are pull requests, and
  at most 100; otherwise one listing per head commit, and one more by author
  when a page does not hold all. At most 200 requests *(prov.)* per `plan`; a
  pull request whose runs were not read waits without an event. The jobs of at
  most 5 completed runs of the author are looked up, which replaces the bound
  "per head repository and actor" of D-220. The behaviour of GitHub's listing
  (counts, the cap of 1000 results of a filtered listing, the creation time
  after a repeated run) is not verified before the practice round.
- **Agreement of two files.** At least three quarters of the kept values, 48
  of 64, are equal within 1e-3, relative. `mean_log` no longer enters. Reason:
  with the rule of D-168, changing one kept value per file, or one large
  prediction in a row that is not kept, avoided the finding. A file whose kept
  values are all equal is never compared, because every constant prediction of
  a task estimates the same portfolio mean and two honest accounts would share
  it.
- **What is said.** `derived_auto` counts the agreeing files per entry, the
  site and the comment say `n of m files agree with <id>`, and the badge is
  `similar`. The badge `derived` stands only for what the submitter declared.
  Reason: a published baseline or a planted file must not turn into an
  accusation.
- **Measured** on open tasks of the practice suites: two model classes that
  differ agree at 4 of 64 positions at most. `PoissonGLM` and `PoissonGLMM`
  are the same model at levels 0 to 2 (64 of 64). With all 160,000 training
  rows, `PoissonGLM` with and without one noise column agrees at 21 to 64
  positions at level 3 and 20 to 55 at level 4, on 99 % against 100 % of the
  rows at 14, on 95 % at 7. A first figure, 11 of 64 at most for fits that
  differ, came from the first 40,000 rows and does not hold. So `similar`
  means the same or nearly the same model, and the rules page says so. The
  threshold was not moved after this measurement, because the text states a
  fact and accuses nobody.
- **Withdrawal.** The note of an amendment `withdraw` is one of five fixed
  sentences, and the site shows only the number of the pull request, the date
  and that sentence. Reason: after a withdrawal the page still printed the
  method and the submission id, which can themselves be the offending text.
  Files are not compared with those of a withdrawn entry, so the original of a
  copied entry can be handed in again; the id stays taken and the quota stays
  used. The ledger is append-only and keeps the record. Four sentences follow
  the request of the submitter and the grounds that the owner approved
  (D-167). The fifth, for a text that breaks the code of conduct, rests on
  `CODE_OF_CONDUCT.md` only and needs the owner's approval.
- **Rescore with exceptions.** Mode `rescore` leaves out withdrawn entries and
  those named in `LB_SKIP`; any other entry whose files cannot be read still
  stops the run, and the message names it. Reason: one lost head commit
  blocked the rescoring of the whole suite. `derived_auto` is kept without the
  ids withdrawn since, which replaces "keeps `derived_auto`" in D-219.
- **Alternatives:** the order of opening with a limit of candidates per
  account (does not stop the old draft); the date of the commit; a lower
  threshold (would mark more honest entries of one model class); free text as
  the reason of a withdrawal.
- **What remains,** accepted for rules 2027.1-r1, because each remedy needs
  more state in the ledger and a maintainer can put every case right. A new
  contributor whose first check run waits for approval
  can be overtaken by a copy; a maintainer then withdraws the copy and the
  author pushes a new commit. A head that ended `void` has no time limit
  behind the others; the comment on it says that a new commit takes a new
  place. Every further account has a turn of its own, and 20
  accounts older than 30 days that close their pull requests between
  `validate` and `reserve` fill a run without using a slot. E503 still gives
  one comment per head commit. The 64 rows are public, so a copy with 17 of
  them changed is not found, nor are averages or copies scaled by more than
  0.1 %.

## D-224 · 2026-12-22 · The four suite and leaderboard workflows and their lock files

Amended by D-240 (2026-12-22): the fallback suite of "Submission check" is `suite-practice` until
runbook step 25, and the archive of uv is pinned by its checksum.

Implements D-163, D-164 and D-168 (package WF; spec §14.9.1, §14.9.2, §14.9.7,
§14.9.10). Nothing here has run on GitHub.

- **Pinned beside the key.** uv has the fixed version 0.12.23 in the job
  `wheel` and in the action `scoring-env`. The lock files carry `--only-binary
  :all:`, because uv also lists the hashes of source distributions, and
  building one would run an unpinned build back end. Python 3.12.15 and numpy
  2.5.3 are those of the committed manifest of `suite-practice`; pandas,
  scipy, python-dateutil and six are the versions with which the tests ran,
  not the newest ones.
- **Build back end.** The wheel that runs beside the key is built with
  hatchling and its dependencies pinned by version and hash in
  `leaderboard/env/build.txt` (`uv build --build-constraints ...
  --require-hashes`). Alternative: leave it unpinned, because the job `wheel`
  holds no secret; rejected, since its product runs where the key is. A new
  lower bound of hatchling needs a new file.
- **Job `record` ignores the switch.** It asks for `main`, a successful
  `validate` and at least one decision. Otherwise switching the leaderboard
  off during a run would leave reserved pull requests closed without an
  outcome.
- **Lost results.** `score` hands on the id of its results artifact. The
  download in `record` may fail only if `score` did not succeed and uploaded
  nothing; this is stricter than the condition in D-220. If results exist and
  do not arrive, `record` stops, the reservations stay open and mode `rescore`
  completes them, so a scored submission is never recorded as `void`.
- **One commit per run.** Every checkout but that of the ledger is of
  `github.sha`. Only `reserve` and `record` keep the credentials.
- **Input `skip`** of `leaderboard-score.yml` is passed on as `LB_SKIP` in
  mode `rescore` and is empty otherwise.
- **Public artifact of the hidden build.** It holds exactly the assets of the
  release, and the build gets the address of the release as `--base-url`. The
  job `draft-release` tests `inputs.mode`, because GitHub does not allow the
  context `env` in the condition of a job.
- **Shell and concurrency.** Every new workflow sets `shell: bash`, which
  stops at a failure inside a pipe and is the same on Windows. In
  `suite-open.yml` a new push replaces the older run of the same pull request;
  no other run is cancelled. GitHub keeps one waiting run per group, so a
  waiting run in mode `reference` or `rescore` that a newer run replaces has
  to be started again.
- **Tests.** `tests/test_workflows.py` states 22 rules as functions on the
  parsed files, each with a broken copy that it must notice, runs the shell
  steps with stand-ins and checks the lock files. The steps of the key
  workflows are listed exactly, so a new or renamed step there needs a change
  of the test. The guards are evaluated by a small reader of GitHub
  expressions, which was not compared with GitHub itself.
- **No repository variable in "Submission check".** Everybody from outside
  sends a pull request from a fork, and there `vars.*` is reported to be empty:
  GitHub's community discussion 44322, open since 2023, quotes an earlier
  sentence of the documentation, "Variables are not passed to workflows that
  are triggered by a pull request from a fork", and many users confirm it; the
  present documentation says nothing (read on 2026-12-22). With the guard on
  the switch alone the check would be skipped and E504 would hold for every
  such participant. The job now also runs for a fork whatever the switch says,
  which costs nothing but its run time, since it has no secret. The suite is
  the variable or, if it is empty, the one that the added `submission.json`
  names, provided it has a lock file; else `suite-2027.1`. Alternatives: a
  constant in the workflow, which would check the entries of the practice
  round against the wrong suite; a committed file with the suite, a second
  source of truth that has to be changed together with the variable.
- **The site never loses its table.** `pages.yml` asks GitHub for the ledger
  branch before the checkout. Only the answer that there is none leads to an
  empty table; a failure stops the job. The first version let the checkout
  fail, so a short outage would have published an empty table over a filled
  one. The scoring run did not have this gap: `plan`, `reserve` and `record`
  refuse a ledger that is not the head of the branch. The two answers of
  GitHub were tried on the project's repository (`false` for the missing
  branch, `true` for `main`).
- **The release wheel is built with the same pinned back end**, in
  `release.yml` and in job `package` of `ci.yml`, because from runbook step 24
  the wheel of PyPI is the one that runs beside the key. Tried locally: sdist
  and wheel build with the options, and a wrong hash stops the build.
- **`queue: max` is not used.** GitHub can now keep up to 100 waiting runs per
  concurrency group. For the sweeps the default is better: they are
  idempotent, the last one is enough, and an account that pushes often could
  otherwise fill the queue for hours. The runbook asks to check that a run in
  mode `reference` or `rescore` really started.
- **Not verified before the practice round:** the outputs of a failed job `score`; all timeouts
  *(prov.)*. (The download of uv is checked against a fixed checksum since D-240.) The environments
  must exist, with their branch rules, before a secret is put into them:
  GitHub creates a missing one without protection when a run names it (its
  documentation says so), and the monthly verify of `suite-hidden.yml` can do
  that before runbook step 12.

## D-225 · 2026-12-22 · The runner of the reference rows

Implements D-170 and D-182 (package BASE; `leaderboard/baselines/run.py`; spec
§14.8.4).

- **Targets.** `baseline-null` and `baseline-glm` predict frequency, severity
  and pure premium (the pure premium of the GLM is the product of its two
  predictions), `baseline-lightgbm` frequency and pure premium, the other four
  rows frequency only. Reason: insbench has no additive, boosted or mixed
  severity model, and FR1 and FR2 are defined for the claim frequency. Every
  row covers all six cells of its targets. Alternative: products with
  `GammaGLM` for the GAM and the GLMM; rejected, because the row would no
  longer be one published model.
- **Settings.** Library defaults on the published columns. At levels 3 and 4
  the GLM and the GAM therefore fit one coefficient per vehicle model and
  postcode; on `suite-practice` they are near 0 at `L4` and below 0 at `L4T`.
  `baseline-glmm` is entered in all six cells although it equals
  `baseline-glm` up to rounding at levels 0 to 2. Alternative: rows without
  the two columns; rejected, because neither D-170 nor the spec names such a
  row.
- **Family rows.** The runner calls the functions of
  `benchmarks/family_risk.py` and copies no rule. It refuses every world
  outside 0-99 before anything is built and keeps each world of FR1 once per
  level and overrides in the output directory. The dictionary depends on the
  rows of the task and is computed per task.
- **Fits that fail.** A fit that a model refuses is an error (exit 1, the
  other rows are kept). With `--null-for-refused` the constant of `Null` is
  predicted and named in the description of the submission and on the page.
  Any other exception is an error and never becomes `Null`. A fit that did not
  converge or was clipped is kept and scored as it is; the record,
  `open_scores.jsonl` and the page name it. On `suite-practice` no fit was
  refused; on `suite-tiny` the GAM is refused at levels 3 and 4.
- **One state per directory.** `run.json` ties an output directory to the
  suite, a digest of the code, the package versions, the platform and the
  family worlds; `fit` and `score` refuse another state. Each record holds a
  digest of the data of its task: other data are fitted again, and `finalize`
  refuses stale files.
- **Track.** `finalize` writes the submission with track `open`, rewrites it
  to `reference` and validates the result, because `finalize_submission` has
  no option for reference rows.
- **Page.** It is a function of `open_scores.jsonl` alone. Cell means floor a
  Score at 0, as the leaderboard does; paired differences use unfloored
  Scores; the resolution is t(0.975, W - 1) sd / sqrt(W) with W the hidden
  worlds of the cell. R-FR2 is judged only when all 8 open tasks of a cell are
  scored.
- **Cost**, extrapolated from `suite-practice` for one process: about 30 min
  for the 48 open tasks and 61 min for all 120 *(prov.)*, against the 20 and
  48 min estimated in the design. In these are 8.6 min for the 500 family
  worlds (measured once). `baseline-gam` needs up to about 6 GB per process.
  The slow test took 328 s and 4.6 GB (measured) before the last edits of the
  review and was not repeated.

## D-226 · 2026-12-22 · The no-go of D-217 as implemented, with two corrections

Carries out D-217. The entries that it amends carry a note.

- **Generator.** `insbench/{config,world,severity}.py` and
  `insbench/components/{lin,nonlin,inter}.py` are byte-equal to commit
  e70412e, the state before the experiment; `components/shapes.py` is gone.
  The two commits that had touched them (8a2545a, ff91df2) held no correction
  that is not about the wide family.
- **Card.** `SCHEMA_VERSION` = `MIN_READABLE_SCHEMA` = 4 and 29 knobs. The
  upgrade from 4 to 5 and its fixtures are gone; the empty table `_UPGRADERS`
  and its chain stay for a later schema. The strict set of knobs and the exact
  integer seeds of D-178 and D-209 stay.
- **Proof against 0.4.** At levels 0-4, worlds 0-23 and 1500 policies, every
  array of the data, the truth and the clean data, both splits, the reports of
  the three targets and the text of the card equal those of insbench 0.4 except
  for the version string (19,776 values). The review repeated this with a
  script of its own on 60 other tasks, 40 of them with overrides (336,274
  values, no difference). Each version reads the cards of the other. `tests/test_frozen.py` compares the
  cards as 0.4 wrote them, without the mapping of D-193.
- **Practice suites.** Both manifests were rebuilt with the public practice
  key. Only the size and the digests of `card.json` in the open tasks and those
  of the open archives changed. `insbench suite verify --regenerate --all`: 12
  of 12 tasks in both.
- **`family_risk.py`** knows one family: no `--structure`, no lines of W5, no
  digest of the family's constants, because it has none that are tuned.
  `confirm` runs W3 only. The registration it asks for has a number of at
  least 218, the word "registration" in its heading and D-174 in its text, so
  no entry up to D-217 can open the worlds 10000-10999. FR1 of levels 0, 2 and
  4 on worlds 0-99 equals the lines of pass 1 exactly.
  S_ref counts only lines of `score_table.py` with empty overrides.
- **What `mark` reports and refuses.** It prints the marks as JSON on stdout
  and, on stderr, N_w, FR1, S_ref, the cap, FR2 and both verdicts of every
  cell, then S_ref in full precision, which the lead compares with the
  registration before `--write`. It refuses a confirmation without a finite
  FR1 (a NaN used to set the mark) and one whose N_w and `world_errors` do not
  add up to 1000. A world left out for a `WorldError` is counted, so N_w may be
  below 1000 (spec §14.3.2).
- **Tests.** The marker `wide`, the option `--runwide` and the weekly job
  `wide` are gone with the tests of the family. The worlds 4000-4019 stay in
  every list of reserved worlds. The tests of the option `--override` moved to
  `tests/test_benchmark_overrides.py`, because the option is general.
- **Documents.** Spec §14.2 is a record without numbered subsections; a number
  §14.2.1 to §14.2.13 in this log means the text at commit ff91df2. Later
  sections keep their numbers. The seed range 100-199 was used only for the
  margin test of the candidate rule (the slow test of D-195 and both passes)
  and has no further use.
- **Correction to D-173.** It asks the documents to state that no constant of
  the family can meet R-FR2. The passes do not support this. FR2 of the wide
  family was -0.063, -0.036, 0.005, -0.007 and -0.044 at levels 0-4 in pass 1
  and -0.059, -0.035, 0.002, -0.010 and -0.049 in pass 2, so R-FR2 (at most
  -0.02) held at levels 0, 1 and 4 in both. Levels 0 and 1 have no
  interactions: there the dictionary is empty and FR2 is a ridge regression
  that learns nothing from other worlds. The sentence is gone from the spec and
  the paper, and the measurement stands in its place. Rules and margins do not
  change.
- **Correction to D-170.** The provisional expectation "levels 1-4 marked,
  level 0 not" is replaced by the tuning result: R-FR1 fails at levels 0, 1
  and 4 and holds at levels 2 and 3. These values decide no mark; W3 and W4 do.
- **Not measured:** FR2 of the family of insbench. W4 gives it per cell from
  the reference rows.

## D-227 · 2026-12-22 · Registration of the family-risk confirmation W3

The registration that step 5 of D-174 and spec §14.14.1 ask for, after the
no-go of D-217. It is committed before any world of 10000-10999 is built.
Nothing in it changes after the run (invariant 9).

- **What is confirmed.** FR1, the Score that the mean log frequency of other
  worlds reaches without any claim of the task (spec §14.3.2), on the one
  family of insbench.
- **Code.** `insbench/` and `benchmarks/` as at commit
  e035137f747dcbb1928f2e8a84f4c95b90dd500a. The run uses an export of the
  commit that adds this entry, which changes neither directory.
- **Worlds.** 10000-10999 at each level 0-4, at the default knobs, on the
  common sample of the level (the test part of the task of world 0). A world
  that raises `WorldError` is left out, is named, and is not replaced.
- **Reference and caps**, from the baselines on the tuning worlds 0-19 with
  seed 0 and 200,000 policies (`score_table.py run FILE --levels L --first 0
  --last 19 --seed 0` at commit 5556d15; the lead recomputed the means from
  the raw lines without the tool):

  | Level | S_ref | Model | Cap = S_ref - 0.08 |
  | --- | --- | --- | --- |
  | 0 | 0.9886362891860166 | `PoissonGLM` | 0.9086362891860167 |
  | 1 | 0.978624541768992 | `PoissonGAM` | 0.8986245417689921 |
  | 2 | 0.8906607437210898 | `LightGBMPoisson` | 0.8106607437210899 |
  | 3 | 0.7555323216537813 | `LightGBMPoisson` | 0.6755323216537813 |
  | 4 | 0.6596648665335958 | `LightGBMPoisson` | 0.5796648665335958 |

  The score files stay in the working notes. Their SHA-256:
  `models_narrow_013.jsonl` c470ce36a719999c56f16964e98b44f91640b5a7229701f84d4e0a240b02e95a,
  `models_narrow_2.jsonl` 64281606cbc7202c34628e3d1de210d8f3847dfd78b4e9fa95476ddeb47e3747,
  `models_narrow_4.jsonl` 6d39d1b3c6964df207133103c51fd02daa41de26f6d605ca88a88d319026a5a7.
- **Rule R-FR1** (D-173): it holds at a level when FR1 is at most the cap.
- **Consequence.** If it fails, every cell of the level carries the mark
  `family-informative`; at level 4 these are `L4` and `L4T`, which share the
  cap of the random split. If it holds, R-FR2 (W4) alone decides the mark. The
  mark changes no Score, no ranking and no quota.
- **What the tuning worlds say** (0-99; they decide nothing): FR1 is 0.9144,
  0.9541, 0.7329, 0.6202 and 0.6380 at levels 0-4, so the rule failed at
  levels 0, 1 and 4 and held at 2 and 3. Level 0 lies only 1.4 standard errors
  above its cap and can turn out either way.
- **One run.** `family_risk.py confirm confirm.jsonl --registered D-227
  --workers N`; the number of workers does not change the result. An
  interrupted run is continued with the same command, which computes only the
  levels that are missing. The result is reported as measured, whatever it is.

## D-228 · 2026-12-22 · Result of the family-risk confirmation W3

The one run that D-227 registers, on an export of commit 3e37b7c, with 4
worker processes: 1598 s, peak 1.1 GB in the main process (macOS arm64,
Python 3.12.15, numpy 2.5.3). 1000 worlds per level were built and none
raised `WorldError`. The lead recomputed every FR1 from the 5000 lines of the
worlds without the tool and got the same floats.

| Level | FR1 | Standard error | Median | Worlds above the cap | Cap | FR1 - cap | R-FR1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.9177 | 0.0011 | 0.9243 | 0.681 | 0.9086 | 0.0090 | fails |
| 1 | 0.9508 | 0.0012 | 0.9620 | 0.919 | 0.8986 | 0.0522 | fails |
| 2 | 0.7338 | 0.0017 | 0.7366 | 0.048 | 0.8107 | -0.0769 | holds |
| 3 | 0.6225 | 0.0016 | 0.6233 | 0.178 | 0.6755 | -0.0531 | holds |
| 4 | 0.6393 | 0.0016 | 0.6403 | 0.882 | 0.5797 | 0.0597 | fails |

- **Consequence**, fixed by D-227: the cells `L0`, `L1`, `L4` and `L4T` carry
  the mark `family-informative`. For `L2` and `L3` R-FR2 (W4) decides.
- **No verdict differs from the tuning worlds**, and none is close: the
  smallest distance to a cap is 8 standard errors, at level 0. The tuning value
  there (0.9144 on 100 worlds) was the lower one.
- **What it means.** A prediction from the public generator code, with no
  claim of the task and only its total set right, scores 0.92 at level 0, 0.95
  at level 1 and 0.64 at level 4, where the best fitted baseline reaches 0.99,
  0.98 and 0.66 on the tuning worlds. At level 4 the two are not on the same
  data: FR1 reads the clean features and the true total, the baselines read the
  published, defective records. The reference row `family-prior`, which reads
  the published records too, has 0.53 in `L4` (D-234). The rule was fixed with
  the clean features before the run and stands. The Score of a leaderboard entry
  at these levels therefore says little about what the entry learned from the
  data; the tracks and the reference row `family-prior` show it.
- The raw file `confirm.jsonl` stays in the working notes; its SHA-256 is
  b2ce67325d1ed337e1e6cdf66dab1c04478c8148644451263f8162bed4c859a1.

## D-229 · 2026-12-22 · FR2 of the family of insbench on the tuning worlds, and what the no-go costs

D-217 and D-226 left FR2 of the remaining family unmeasured. It was run after
D-228 with the code of commit 3e37b7c on the tuning worlds only
(`family_risk.py fr2 --levels 0 1 2 3 4 --first 0 --last 19 --pca`; 200,000
policies, dictionary from worlds 20-99, 28 min, 2 processes). The lead
recomputed the means from the raw lines. The values decide no mark; W4 does, on
the open tasks of the suite.

| Level | Dictionary model | Best baseline | FR2 | Worlds in which the dictionary wins | FR2, wide family (pass 1, pass 2) | Second line, this family | Second line, wide (pass 1, pass 2) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.9267 | 0.9886 | -0.0620 | 0 of 20 | -0.0629, -0.0587 | 0.9287 | 0.9287, 0.9287 |
| 1 | 0.9439 | 0.9786 | -0.0347 | 0 of 20 | -0.0360, -0.0351 | 0.9287 | 0.9287, 0.9287 |
| 2 | 0.9130 | 0.8907 | 0.0223 | 19 of 20 | 0.0046, 0.0021 | 0.9209 | 0.8498, 0.8530 |
| 3 | 0.7572 | 0.7555 | 0.0017 | 11 of 20 | -0.0073, -0.0095 | 0.7741 | 0.7080, 0.7165 |
| 4 | 0.6339 | 0.6597 | -0.0258 | 1 of 20 | -0.0435, -0.0489 | 0.7666 | 0.7030, 0.7129 |

- **Reading.** The dictionary model is a fitted model: it learns the shapes of
  the interactions from other worlds of the public generator and their
  strengths from the claims of the task. At level 2 it beats every baseline of
  the package. R-FR2 (at most -0.02) fails at levels 2 and 3 here. If W4
  agrees, all six cells of `suite-2027.1` carry the mark `family-informative`.
- **The second line is no Score of a model.** It is the ceiling of a class with
  the leading directions of 99 other worlds, less an assumed cost of 0.00025
  *(prov.)* per parameter. It says what a better use of the generator code
  might reach: more than the best baseline at levels 2, 3 and 4.
- **Correction to D-217, "What is lost".** That paragraph compared FR1, where
  the two families are close. By FR2 the wide family was the better one at
  levels 2 to 4: the lead of the dictionary was 0.018 to 0.020 smaller at level
  2, 0.009 to 0.011 at level 3 and 0.018 to 0.023 at level 4, and the second
  line was 0.05 to 0.07 lower. So the no-go costs some protection against
  readers of the generator code. The verdict stands: level 0 missed the drift
  criterion in the last allowed pass (3.82 of 4 noise sd in one world; level 1
  also missed a realism check), FR2 had no part in that rule, and even the wide
  family failed R-FR2 at levels 2 and 3. The fall of the second line says little
  at levels 2 and 3, because the dictionary model of the wide family lies above
  its own line there.
- **What the documents say.** The limitations page, spec §14.3.7 and the paper
  give this table. Entries that use the generator code or other worlds declare
  it and stand in their own track (D-170); the reference row
  `family-dictionary` shows on the leaderboard what that is worth.
- **After 1.0:** a family that varies the interactions more, as a new knob
  value with its own registration, is the measure that this table supports.

## D-230 · 2026-12-22 · Docstring examples complete, without allow-lists

Amends D-180 and D-204.

- **Decision:**
  - Every stable public object has an example that runs in the fast suite.
    `MISSING_EXAMPLES` (41 entries) and `INTERNAL_REFERENCES` (16 entries) are
    deleted from `tests/test_docs.py`: a new public object without an example,
    or a public docstring that names an internal module, fails. Cached
    properties count as properties. `NOT_COVERED` keeps the four members outside
    the contract, and a test checks that they exist.
  - The examples use only `insbench`, `insbench.baselines`, numpy, pandas and
    the standard library, and print rounded values, booleans, shapes or names.
  - Tables in public docstrings are Markdown pipe tables, because the site
    showed the reStructuredText tables of `Report`, `Model` and `Null` as raw
    text.
- **Evidence:** no code changed (three separate AST comparisons with commit
  3e37b7c, one by the lead). On macOS arm64 the doctests pass in the reference
  environment, with numpy 2.1.0 (Python 3.11.17), 2.2.6 and 2.4.6 (3.12.15),
  and, without the examples that need statsmodels, 2.3.5 (3.13.16) and 2.5.5
  (3.14.6). Linux and Windows wait for CI.
- **Corrected on the way:** `make_task` said that the drift knobs are off at
  every preset (level 4 sets them); equal data was promised on every supported
  numpy instead of the verified releases (D-176); the balance of a Poisson fit
  holds only when no column is set to 0.
- **Alternatives:** empty lists as a place for exceptions (they invite new
  ones); a test that forbids internal imports in the examples too (stricter
  than spec §14.10.4, and no public example has one).
- **Rationale:** a user can copy and run every example, and the rule has no
  hidden exceptions.

## D-231 · 2026-12-22 · Package data of `suite-2027.1`

Carries out D-157, D-158 and spec §14.4 to §14.6.

- **Decision:**
  - The definition is a function of the rules of spec §14.4, written as code in
    `tests/suite/test_suite_2027_1.py` (`write_definition`). The committed
    definitions of all three suites equal its output byte for byte.
  - The manifest is the output of `insbench suite build --suite suite-2027.1
    --open --manifest-only` at 1.0.0.dev0, status `open-only`. Its `bytes` and
    `sha256` are null, because only insbench 1.0.0 may write files of this
    suite (D-164).
  - `key_commitment` is null in both files until the owner has created the key
    (runbook step 17).
- **Measured** on one machine (macOS arm64, Python 3.12.15, numpy 2.5.3): all
  48 open worlds were built once before the manifest was written; none raised
  `WorldError`, so no seed was replaced. `verify --regenerate --open` gives 0
  mismatches in two runs (68 s and 0.89 GB on the quieter machine). The open
  archives have 1.62 GB together, from file bytes made in memory.
- **Checked by the reviewer** with code that imports nothing from
  `insbench.suite`: the three definitions with the 72 descriptor hashes, and
  the 48 open tasks rebuilt with `make_task` and own digests, without a
  difference.
- **Alternatives:** a generator script in `tools/` (one more file for a thing
  that is written once per suite); a JSON file kept by hand (nobody could check
  it against the rules); another version string in a copy, to have the files
  early (goes around D-164).
- **Rationale:** the frozen file can be derived again from the text that
  defines it.

## D-232 · 2026-12-22 · Release checks and tests that hold on another machine and at 1.0.0

Amends D-164 and D-186 in check M3; found by package DATA and its review.

- **Decision:**
  - Check M3 compares the data of the open tasks and not the compressed bytes:
    names, rows and exact digests equal, float digests by the rule of spec
    §14.6.3. Written as JSON equality it refused every correct commit X+1,
    because the open-only manifest has no `bytes` and `sha256`.
  - The pull request "suite-2027.1 key commitment" sets the commitment in the
    definition and in the open-only manifest (M4 compares the two manifests).
  - The entries of the `include` list of the sdist start with `/`. Without it
    `README.md` matched in every directory, four files of `leaderboard/`
    shipped, and check D5 failed.
  - A test may not assume that files built in the test have the bytes of the
    committed practice manifest, or that the running version is not 1.0.0. Ten
    tests did. In `test_verify_reads_no_file_of_another_size` the call without
    a manifest now compares the set of files read; the exact list is checked
    with the manifest given. One test compressed twice and failed when the
    clock changed between the two calls.
  - `python -m leaderboard.sweep check-pr` stops with a plain message while the
    manifest is `open-only`. It reported every hidden prediction file as E102.
- **Alternatives:** no M3 (then a changed open half would pass); a practice
  manifest per platform (they are committed once); to skip the tests on other
  machines (the check is lost where it matters).
- **Rationale:** compressed bytes and the version in `task.json` differ between
  machines and versions, and spec §14.6 allows that.

## D-233 · 2026-12-22 · Pages of the suite, and how participants get practice files

Extends D-180.

- **Decision:**
  - `docs/api/suite.md` has one directive for each of the 11 names of
    `insbench.suite.__all__` and for the 9 types in their signatures (a test).
    The output in `docs/api/cli.md` is copied from real runs on `suite-tiny`
    with the public practice key. The example of `docs/suite.md` runs in the
    fast suite.
  - `docs/leaderboard/submit.md` is a complete walk from the fork to the pull
    request. It was replayed up to the local commit; the steps on GitHub wait
    for the practice round (X10).
  - Participants of the practice round build the files of `suite-practice`
    themselves, or download the release and pass its `manifest.json` with
    `--manifest`. The practice manifest in the package can never match a
    release, because `task.json` and `card.json` name the insbench version.
    `suite-2027.1` does not have this problem: its complete manifest comes from
    the build of the release itself.
  - Pages for users write formulas as text, and a test refuses TeX there: the
    site loads no MathJax (open point of D-180, now closed). The reference
    record (spec, decisions, calibration, runbook) keeps TeX, which GitHub
    renders.
- **Alternatives:** to commit the manifest of the practice release into the
  package afterwards (one more commit for a suite that proves nothing); a copy
  of MathJax under `docs/` (about 1 MB *(prov.)* and a licence file for a
  handful of formulas).
- **Rationale:** a newcomer must reach a valid submission with the site alone.
- **Open:** no public function returns a `Manifest`, so `read_submission` and
  `score_submission` need the command line or an internal function. The
  namespace is provisional; an additive `read_manifest` can come in a minor
  release.

## D-234 · 2026-12-22 · Baseline results on the open tasks, W4 and the marks of `suite-2027.1`

Carries out D-182, W4 of D-174 and the marks of D-170.

- **Run.** `leaderboard/baselines/run.py fit` and `score` on an export of commit
  ed4d710, once, seven reference rows on the 48 open tasks (macOS arm64, Python
  3.12.15, numpy 2.5.3, LightGBM 4.7.0): 16 min, 4.1 GB peak for
  `baseline-gam`, 2.4 GB for the other rows with 3 processes. No model refused
  a task. `docs/results/suite-2027.1-open.md` is generated from
  `open_scores.jsonl` (SHA-256
  7abd73b2505116aa55ee42f5373901136e27265062c7be4f5f07b6027b77bebe; it stays in
  the working notes and can be made again with the three commands on the page).
- **W4**, computed by `family_risk.py mark` and recomputed by the lead from the
  raw Scores:

  | Cell | `family-dictionary` | Best fitted baseline | FR2 | Dictionary wins | R-FR2 | R-FR1 (D-228) | Mark |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `L0` | 0.9358 | 0.9904 (`baseline-glm`) | -0.0546 | 0 of 8 | holds | fails | yes |
  | `L1` | 0.9463 | 0.9817 (`baseline-gam`) | -0.0354 | 0 of 8 | holds | fails | yes |
  | `L2` | 0.9166 | 0.8998 (`baseline-lightgbm`) | 0.0169 | 7 of 8 | fails | holds | yes |
  | `L3` | 0.7727 | 0.7692 (`baseline-lightgbm`) | 0.0034 | 5 of 8 | fails | holds | yes |
  | `L4` | 0.6476 | 0.6734 (`baseline-lightgbm`) | -0.0258 | 0 of 8 | holds | fails | yes |
  | `L4T` | 0.6099 | 0.6439 (`baseline-lightgbm`) | -0.0339 | 0 of 8 | holds | fails | yes |

- **The marks** are written into `leaderboard/rules/suite-2027.1.json` with
  `mark --write`, once: `family_informative` is true for all six cells. They
  change no Score, ranking or quota, and the rules version stays 2027.1-r1.
- **What it means.** The mark no longer separates cells: it holds for the whole
  suite. The dictionary model comes within 0.06 of the best baseline in every
  cell and beats it in two; in `L0` and `L1` there are no interactions, so it
  takes nothing from other worlds there. The prior, which sees no claim but the
  total, is within 0.06 in `L0` and `L1` and 0.14 to 0.17 below in the other
  four cells. A reader has to look at the tracks and at the two `family` rows.
- **Resolution** of a cell (half-width of the 95 % interval of a mean paired
  difference over 12 hidden worlds, frequency), in place of the provisional
  values of D-158: 0.003 to 0.010 between `baseline-glm` and `baseline-gam` at
  levels 2 to 4; 0.012 to 0.031 between `baseline-lightgbm` and
  `baseline-glmm`; up to 0.055 for pairs of fitted models with one of the two
  flat models at levels 3 and 4. The sentence of the rules that differences of 0.01 to 0.02 are
  no evidence stands.
- **Alternatives:** none open. The rules, the margins and the tasks were fixed
  before the run.

## D-235 · 2026-12-22 · Release path after a rehearsal of 1.0.0 and an audit of the runbook

Extends D-164, D-181, D-185 and D-201. Decided by the lead; nothing here is
public or changes data.

- **How it was found.** The states `1.0.0rc1` and `1.0.0` were built in scratch
  copies, and a reviewer walked through `docs/release.md` with the real tools on
  invented manifests. A second reviewer tried to refute each finding.
- **Tagged commit.** D-164 puts the tag on X+1. A repair that changes no
  generated data may follow X+1: then all gates G1-G7 run again on the repair
  commit and the record names it. `release_check` already accepted this, and the
  specification forbade it. A repair between X and X+1 stays refused (M1).
- **New checks** of `tools/release_check.py`. S9: a final version has the key
  commitment in the definition and in the manifest of every suite; without it the
  hidden build refuses every key, after the release merge. S10: `README.md`
  and five pages of the site hold no text of the time before the release at a
  final version, and the README has no relative link; PyPI shows this text
  and never lets it change. T5: the tag is refused while the manifest of a suite
  is open-only (X in place of X+1). T3 asks for two different runs for G5.
- **`release.yml`.** twine and the smoke test install code that no hash pins.
  They run in a job of their own after the upload of the files, so that this code
  cannot change the wheel that later runs beside the key.
- **Point of no return.** It is the approval of the hidden build (runbook step
  19), not the publication of the release: the repository is public by then, and
  every signed-in user can read the artifact of the run. The runbook said the
  opposite.
- **The table page** no longer says whether the leaderboard is open:
  `build_site` does not know the switch, and the sentence would have been wrong
  in the practice round.
- **README links.** Before 1.0.0 they point to files of the repository; from the
  release on they are addresses of the site or of a file on `main`. One test
  checks both forms against the tree.
- **Open, for the owner:** the approval setting for pull requests from forks
  (runbook step 8). The strict one needs a click for every push of every
  participant; the weaker one fits the unattended scoring of O7.

## D-236 · 2026-12-22 · Corrections after the audit of the specification and the documents

Two reviewers read the specification and every public page against the code, two
others tried to refute the findings, and the lead applied what held. No data, no
threshold and no rule changed.

- **What a reader would have met.** The README described version 0.4 and a private
  repository. The notebook stopped at code cell 12, because a card of level 2 has
  empty parts since v0.3; a test now runs its cells. Run again, every Score,
  ceiling and coefficient in it equals the stored output of insbench 0.1.
- **Checklist.** `1.0.0` "needs X9–X13" was circular, because X13 contains the tag.
  The tag needs X9–X12, and X13 closes the stage. Amends D-184.
- **Disclaimer.** "Nothing in the documentation describes a real portfolio" was too
  broad: `docs/calibration.md` has aggregates of freMTPL2. The pages now say that
  no generated number does. The comparison of the driver-age effect with real
  portfolios is deleted from the limitations page and from spec §14.12, because
  it had no source.
- **FR1** is not a prediction "without any data of the task": it reads the features
  and no claim, and its total is set to the true one. Corrected on every page.
- **Resolution** (spec §14.4): the provisional ranges of D-158 are replaced by
  those of D-234.
- **§10.10** now has the table of the 40 Wald p-values of D-179, copied from the
  notes of the one run; no reserved world was built again.
- **Issue form** "Contact the maintainers": blank issues are off, so the fallback of
  `SECURITY.md` and a request for withdrawal had no form.
- **Rules page.** It said that the owner had approved the rules as they are. The
  owner approved the draft (D-167); the changes of D-223 (order of the queue,
  comparison of files, withdrawal) wait for approval, and the page says so.
- **Open, for the owner:** that approval, and the fifth ground for withdrawal, "a
  text that breaks the code of conduct" (D-223). In the overview, the testing table
  still says "nightly CI" for the statistical tests, which run weekly (D-181).

## D-237 · 2026-12-22 · Probing and selection numbers measured on the open tasks

Carries out the re-measurement that spec §14.8.7 asked for (D-167, D-168). No
quota, grid, rule or generated number changes.

- **Run.** `benchmarks/probing.py` on the 48 open tasks with the predictions of the
  seven reference rows (D-234) and 760 fits of variants: about 20 min, at most 3
  processes, 4.8 GB peak for `PoissonGAM` at level 2; raw output SHA-256
  7ba8b46f463ae12e121700ad871a78c6b8441ffa2ab26ef60c82b52eb1a89a63. All 576
  reference Scores came out equal to `open_scores.jsonl`.
- **Definitions** stand at the top of the script. Numbers 1 to 4 were fixed before the
  first run, except the row `baseline-glmm` and the correction of a model with the other
  open worlds of its cell (`recalibrated`). Number 5, the stronger actors, was added by
  the review when the results of 1 to 4 were known. Its first form (raking coarse totals)
  lost Score and was replaced. The review recomputed the main numbers with its own code.
- **Selection.** The interaction sd of candidate and world is 0.0014 to 0.0047 for
  nine variants of `LightGBMPoisson` and 0.0028 to 0.0144 for close reference rows of
  different kinds, so `sigma_c` is 0.0004 to 0.0014 and 0.0008 to 0.0041 in place of
  0.0038 to 0.0058. The old value took the sd of a paired difference (D-098) for the
  interaction sd, a factor of sqrt(2), and was not measured on variants of one model.
  The old formula holds only for one candidate per cell. An actor who mixes candidates
  world by world gains more with many submissions: with every scored slot of a year
  0.019 (up to 0.028 in one cell) for models of different kinds in place of 0.010, and
  0.003 (up to 0.006) for the variants.
- **Probing.** Gain on a cell mean, `baseline-lightgbm`, with every scored slot of a year:
  0.025 (0.010 to 0.039 by cell) for an actor who reads one total per submission, 0.035
  (0.014 to 0.054) for the best use of the bits of `n_floored`. The old text said 0.010
  to 0.013. One account in a year: 0.0005 to 0.001, at most 0.004 in a cell for any
  baseline. A regression baseline gains no more than the strong model (0.031 for
  `baseline-glmm`): the 0.05 of the old text was mostly an error that every world shares and
  that the open tasks show for free.
- **Gaps in the old analysis.** A block can be scaled down as well as up; then a 1 % block
  is read to 2.1 to 2.8 % in place of 11 to 14 %. Doubling one prediction moves a Score by
  at most 4.2e-3, not 7.1e-4; with a prediction at the lower limit of the format, 10 to
  84 of the 320,000 test policies of a cell can be read one at a time, at best to about
  14 %. Not every probe floors a world: dithering and mixing by world leave no mark.
- **What stands.** Differences of 0.01 to 0.02 on the table are no evidence, because of
  the resolution of D-234 (0.006 to 0.031 between `baseline-lightgbm` and
  `baseline-glmm`, 0.002 to 0.055 over all pairs of different fitted baselines), the grid,
  and what many submissions can add. E502 stays the limit that matters.
- **Limits.** Eight worlds per cell: the 95 % interval of an interaction sd reaches
  from 0.7 to 2.0 times its value. The selection numbers assume normal, independent
  candidates of equal merit. The probers know the Score without the probe and the Excess
  of the best constant, and read one-way totals and deciles only. The gains are no
  proven bound.
- **Alternatives:** citing the models as fitted (rejected: `LightGBMTweedie` would
  "gain" 0.06 from 12 submissions by a factor that the open tasks give for free);
  citing the best mix of a fixed menu of totals at the bits of the floor (rejected: 0.019
  for `baseline-lightgbm`, less than the simple prober gets); citing the ceiling of
  16.09 bits as the main number (rejected: we know no construction that reaches it;
  0.061, up to 0.111 in one cell, is stated beside it).
- **Open, for the owner:** whether a later rules version should raise the lower limit
  1e-9 of a frequency prediction (E305), which would narrow the downward probes.

## D-238 · 2026-12-22 · First runs on Linux and Windows: ten causes repaired

The repository has been public since 2026-12-22, between 08:19 and 09:19 UTC (a run
at the first time was refused, one at the second ran). The lead did not change the
visibility. Since then GitHub Actions runs, for the first time since v0.2, and the
lead noticed it only at 16:42 UTC. The runs of the day were red. Runbook steps 1 and
8 are therefore done, except for the approval setting of step 8.

- **The data are the same everywhere.** Every golden snapshot and the frozen manifest
  passed on Linux and Windows at both ends of the numpy range, on Linux at numpy 2.2,
  2.3 and 2.4, and on macOS. Six of the 48 open tasks of `suite-2027.1`, one per
  cell, and all 12 tasks of `suite-practice` were reproduced on Linux and Windows; a
  run for a pull request rebuilds no more. All 48 were rebuilt on macOS only, locally.
  No generated value changes here.
- **The library.** (1) The two readers of the suite files passed `float_precision` to
  `pandas.read_csv`, which pandas 3.1 deprecates; they pass it only before 3.1. The
  default parser of pandas 3.1.2 read 1.2 million doubles back bit for bit. (2)
  `PoissonGLM` and `PoissonGAM` failed on a rank-deficient design where the linear
  algebra library raises for a singular information matrix; now the covariance is
  NaN there, as it was elsewhere. (3) Two HTTP answers were left open: that of a
  refused redirect in `insbench suite fetch`, and that of a failed health check of the
  leaderboard. (4) `insbench suite pack` refuses a number beyond the floats with a
  message of its own; pandas 2.x, 3.0 and 3.1 treat it in three ways.
- **The tests.** (5) git 2.56 packs branch files on its own, and a helper looked for
  the loose file. (6) Names of parametrized tests were longer than an environment
  variable of Windows may be; `tests/conftest.py` shortens them now. (7) Path separators, and (8) line ends: `.gitattributes`
  now gives LF on every system. (9) `python -m json.tool` colours its output file
  under `FORCE_COLOR` from Python 3.14 on. (10) Four test modules did not
  say that they need the baseline extra.
- **Manifests.** The README in the data files gave the deprecated option as the first
  advice. It is corrected, so the manifests of `suite-tiny` and `suite-practice` were
  built again: the README, the recorded version and the archives, task files and card
  files that contain them differ, no data file and no column digest does. The manifest of
  `suite-2027.1` records no README before the hidden build.
- **Why it was not seen locally.** The development environment holds pandas 3.0.6 and
  git 2.50.1. The whole suite now also runs before a push in throwaway environments
  with the newest versions, with the core dependencies only and at the lower bounds.
- **Pre-release versions** (numpy 2.6.0rc1, scipy 2.0.0rc1, Python 3.14): every golden
  snapshot passed. One test added an integer without a unit to a date, which numpy 2.6
  deprecates; it is corrected. What still fails there is meant to fail or is not ours:
  the warning of an unverified numpy (D-176), and a deprecation of scipy inside
  statsmodels.
- **The label of the numpy list** ("macOS arm64 only, CI pending") stays until the release
  pull request, because only runs on the release commit count (D-176, X9).
- **Not repaired.** Jobs for macOS are cancelled at times because GitHub has no free
  runner ("The job was not acquired by Runner"); they are started again.
- `1.0.0rc1` is the last commit of the stage (D-181): nothing was tagged or uploaded,
  so these repairs do not make an rc2.

## D-239 · 2026-12-22 · Stage accepted, name fixed, practice round prepared

The owner merged the stage (pull request 6, merge commit 96b3d94), confirmed that the
repository was made public by the owner, fixed the name `insbench`, and told the lead to
carry out the next steps of the runbook and to take the recommended decisions.

- **Name** (owner): `insbench` is final. This answers D-001 and the open question of the
  overview. PyPI had no project of this name on 2026-12-22; only the first upload takes it.
- **Rules 2027.1-r1** (lead, on that instruction): the changes of D-223 are in force: the
  order of the queue and the turns of the accounts, the comparison of files, the limit
  of rejections (E503) asked before the files are read, and what a withdrawn entry shows. A text that breaks the code of
  conduct is the fourth ground and the fifth fixed sentence of a withdrawal. Nothing had been
  scored before, so the number of the rules stays r1.
- **Pull requests from forks** (lead): GitHub asks for approval only for people who are new to
  GitHub. Reason: scoring is unattended (O7), the run holds a read token and no secret, and an
  entry that waits for a click can be copied and handed in first.
- **Lower limit of a frequency prediction** (lead): the next version of the rules raises it above
  1e-9 (E305, D-237). The value follows from a measurement that shows that no reference row
  and no reasonable model reaches it. Rules r1 and the format of 1.0.0 stay as they are.
- **Overview** (lead): the testing table says "weekly CI" for the statistical tests (D-181).
- **Settings on GitHub**, made by the lead as the runbook gives them: pinned actions required
  (step 2); the rulesets `main`, `release-tags` and `leaderboard-data` (9); private vulnerability
  reporting (10); Pages (11); the environments `suite-practice`, `suite-2027-1`,
  `suite-2027-1-build`, `pypi` and `github-pages` (12); the variables and labels of the practice
  round (13). The only secret is that of `suite-practice`: the practice key, which is public.
  `github-pages` had been created without a rule by the run of "Site" that the merge started,
  as step 12 warns; it has its rule now.
- **The owner** added the pending publisher on PyPI (15) on the same day.
- **What stays with the owner:** the outside person (14) and everything from step 17 on. The
  master key is never made in a session of an agent.
- **Alternatives:** one approval per outside run (rejected: see above); raising the lower limit now
  (rejected: it changes a frozen format without a measured value).

## D-240 · 2026-12-22 · Corrections before the practice round, after a dry run of it

An agent that had only the site followed "How to submit" in three fresh installations up to the
commit and tried about 45 mistakes of a newcomer. A second one compared the workflows with
GitHub's documented behaviour. Neither opened a pull request. This is preparation, not X10.

- **How to submit.** The unchanged example gives everybody the same files, so only the first
  person can have it scored (E404, E405); the page says so now. Its remedy for E404 and its way to
  a second entry both ended in E402. It names the fork, all cells, E101 and E402 now.
- **The site** links to the repository. `repo_url` is not set, because its script asks a third
  party, against D-180. The empty table says that the suite is a practice suite.
- **Declaration `uses_generator_code`.** Building the files of a practice suite with `insbench
  suite build` is no such use. The example already declared that; the rules did not say it.
- **Submission check.** Without the repository variable, an entry that names no known suite is
  checked against `suite-practice` until the leaderboard of `suite-2027.1` opens; before, a
  forgotten `submission.json` was answered with a line about the manifest of `suite-2027.1`. An
  entry for a suite without hidden tasks gets a sentence in the summary.
- **uv beside the key.** Contrary to what the action said, the download was compared only with a
  checksum that `setup-uv` reads at run time from a file outside this repository, because its own
  list ends before 0.12.23. The SHA-256 is an input now, equal to the one that the release of uv
  publishes and to that of the downloaded archive. The same holds for `release.yml`, whose wheel
  goes to PyPI and later runs beside the key.
- **Mode `reference`** names a pull request that it leaves out because its head commit is decided.
- **Alternatives:** no E405 in the practice round (rejected: the round would test other rules).

## D-241 · 2026-12-22 · First live runs of the practice round and of the weekly workflow

Runbook steps 4 and 14, as far as they need no outside person. The runs are progress, not gate
evidence.

- **Practice files.** The workflow "Suite (hidden)" built `suite-practice` at 96b3d94. Every
  value equals the manifest in the package within 1.8e-13 relative (Linux against macOS); no
  hidden archive holds a label, a truth or a seed. They are published as the release
  `suite-practice`.
- **Scoring on GitHub.** The reference rows `baseline-null` (pull request 9, before D-240) and
  `baseline-glm` (pull request 11, after it) went the whole way: check, sweep, reservation,
  score, record, comment, closing, site. The bot created the branch `leaderboard-data` under its
  ruleset. The workflow "Site" started by itself after every scoring run, so its commented
  `schedule` stays off (D-169). The 18 published hidden Scores of `baseline-glm` equal a
  computation from the formulas of the specification that does not use the scoring code.
- **Weekly workflow** at 96b3d94: the jobs `slow`, `v03` and `v04` passed, the first time on
  Linux: 7368, 42 and 22 tests.
- **Time limits.** `prerelease` reached its limit of 30 min; it has 120 now. The longest runs of
  the other jobs took at most 66 % of their limits (`slow`, 80 of 120 min); the jobs of the
  scoring run took about a minute at most.
- **Dependabot** opened one pull request for the workflows and one for `.github/actions`. Each
  alone breaks the rule that an action has one pin everywhere. The updates are grouped by name
  now. GitHub's documentation does not say whether this holds for actions; the next update shows it.
- **Still open for X10:** a pull request from a fork by another account, with the check of its
  age and the place in the queue, and a run whose job `score` fails.

## D-242 · 2026-12-23 · The release does not wait for the outside person

- **The owner** told the lead on 2026-12-23 to go on as if the practice round had ended well.
- **What happened:** no outside person has submitted. On that day the repository had no fork, and
  no pull request or issue by another person. X10 is therefore open, not passed, and no text of
  the project may say or suggest that somebody outside has submitted.
- **What changes:** step 17 and the tag `v1.0.0` no longer wait for X10. The criterion itself
  stays as it was written. The first person who submits without help meets it, on
  `suite-practice` until step 25 and on `suite-2027.1` after it, and the lead records what the
  person had to ask. The overview's clause "an external participant submits a result without help
  from a maintainer" is unmet until then, and the stage report says so.
- **The risk:** on GitHub no pull request from a fork has been scored yet. That way was tried only
  with the local forge and compared with GitHub's documentation (D-224, D-240). A fault there
  would stop entries; its repair needs no change to the data or files of a suite.
- **Alternatives:** recording X10 as passed (rejected: it did not happen); waiting for the person
  (not wanted by the owner).

## D-243 · 2026-12-23 · What the release pull request of 1.0.0 contains

- **Texts ahead of the facts.** README, the site and the package describe the day on which 1.0.0
  is published, because PyPI never lets the text of a version change. From the merge (commit X)
  to step 23 they are ahead of it by hours or days. They say that the leaderboard of
  `suite-2027.1` opens after the release. The checklist and the roadmap claim no step before
  it has happened; the preprint, which is not published, describes the same day as the README.
- **Verified numpy.** Spec §14.11.4 asks for the golden snapshots on three systems, but
  `golden-numpy` ran 2.2, 2.3 and 2.4 on Linux only. On macOS arm64 there was the local check L2, on
  Windows nothing. The job runs on the three systems now, and the label "macOS arm64 only, CI
  pending" goes away. The names of the new checks are not required by the ruleset, as before.
- **Interface.** `tests/api/public_api_1.0.0.json` is the snapshot of `1.0.0rc1`, unchanged.
- **PyPI page.** The project addresses gain "Documentation".
- **Dates.** `CHANGELOG.md` and `CITATION.cff` carry the day of the merge. If the tag follows on
  another day, both keep it: the manifest commit may change the changelog, but not `CITATION.cff`
  (check M1), and the two dates are equal.
- **The practice suites** keep the manifests written by `1.0.0rc1`; a comparison ignores the
  version (D-161).
- **Order.** The pull request "suite-2027.1 key commitment" comes first: without it check S9 fails,
  and so do the tests of this one. Replacing the two `null` values gives, byte for byte, the
  manifest that `insbench suite build --open --manifest-only` writes (tried with a value that
  belongs to no key).
- **Copied commands.** zsh, the shell of macOS, takes a `#` behind a typed command as an argument.
  `pip install insbench   # ...` failed there, so the pages for users and the runbook have no such
  comments any more, and a test keeps it so.
- **A stale pull request.** The bot told its author to reopen it. On GitHub nobody without the
  triage role can reopen what the bot closed, so the text asks for a new pull request now.
- **Left for later:** after step 24 the scoring runs with the wheel of 1.0.0, whose only rules are
  2027.1-r1. A later version of the rules would reject every entry with E499, and CI would not show
  it. `leaderboard/sweep.py` has to learn later rules by itself before the rules change for the
  first time; it is not part of the wheel, so this can follow the release.
- **Alternatives:** weaker words on numpy (rejected: a run costs minutes); a README that describes
  the state before the release (rejected: it would stay on PyPI).

## D-244 · 2026-12-26 · After the release of 1.0.0

- **What happened.** The owner made the key (2026-12-24), merged the release (X = `acd0d02`),
  approved the hidden build, merged the manifest (X+1 = `814fdd4`) and the record, published
  `suite-2027.1` and tagged `v1.0.0`; insbench 1.0.0 is on PyPI since 2026-12-26. The runs are in
  `docs/release-records/1.0.0.md`.
- **Checks on the published files.** `suite-2027.1` fetched without a login: 120 tasks, 0 mismatches.
  The wheel and the sdist on PyPI equal, byte for byte, those of a build of the tag on macOS. Clean
  installs on Python 3.11 (lowest versions), 3.12 and 3.14 reproduce the open tasks `L0-O01` and
  `L4-O01`.
- **Version.** `main` carries `1.0.1.dev0`; the classifier goes back to 4 and `CITATION.cff` loses its
  date until the next release (checks S2 and S3).
- **Scoring environment.** `leaderboard/env/suite-2027.1.txt` pins `insbench==1.0.0` with the hash
  of the wheel on PyPI. A run on `suite-2027.1` no longer uses the wheel of the checked-out commit, so
  a change of the package on `main` cannot reach the key. `suite-practice` keeps the job wheel: its key
  is public, and every version of insbench builds a practice suite.
- **Runbook.** Corrected where the release showed a gap: a job without a runner, a secret that does
  not match, a new numpy release between two steps, no second hidden build after step 20, and the text
  of the suite release.
- **Found by the review before the publication, for 1.0.1.** None touches data.
  (a) `insbench suite verify DIR --full` on macOS reports `card.json: float floats` for 40 of the 48
  open tasks. The card values in question are means and intercepts that are zero up to rounding (at
  most 4e-16 apart in the 8 cards measured), which a purely relative tolerance refuses; every table
  agrees, and the gates use `--regenerate`.
  (b) `docs/suite.md` promises equality of `load_part` and `open_task` without naming the tolerance
  between platforms.
  (c) A second `suite fetch` into a directory needs `--overwrite` even for other cells, because the
  postcode table, `README.txt` and `manifest.json` are there already. `docs/suite.md` does not say so,
  and `docs/api/cli.md` gives the general rule only.
  (d) `verify` reports a closed output pipe as a directory that it cannot read.
- **Alternatives:** the date of 1.0.0 kept in `CITATION.cff` beside the development version (rejected:
  it would date a version that does not exist).

## D-245 · 2026-12-26 · Four small faults of 1.0.0 repaired

- **`verify --full` and rounding.** The full mode compared the floats of `card.json` and `task.json`
  with a relative tolerance of 1e-10 only. The means and intercepts of centred components are zero up to
  rounding, so two platforms disagree about them in every digit: 40 of the 48 open cards of
  `suite-2027.1` failed on macOS. Four of these cards also hold a small fit coefficient that differs by
  more than the tolerance, by a relative 1.05e-10 to 3.44e-10 and an absolute 6e-15 to 1.6e-13 (tasks
  L2-O04, L3-O04, L4-O08 and L4T-O07; coefficients of 1.7e-5 to 1.6e-3). The mode accepts an absolute
  difference of 1e-12 too, which covers both. It is the wider of the two tolerances for every JSON
  number below 0.01. Why 1e-12: among the 172,121 floats other than zero in these cards there is none
  between 1e-13 and 1e-6, so no value that carries meaning can pass as zero, and the smallest of them
  (5.6e-6) still has to agree in six digits. Cards are not data in the sense of `docs/stability.md`. The
  columns of the tables keep the purely relative tolerance, and the digests of `--regenerate`, which the
  gates use, are unchanged.
- **A reader that has gone.** An `insbench suite` command that cannot print a line because its reader
  has closed the pipe ends with status 1; status 0 would claim a report that nobody got. `list`,
  `verify` and `check-submission`, which write no files, say nothing. The others name the output, not
  DIR: `build` and `fetch` leave DIR as it was if a progress line is lost, `keygen` and `reveal` remove
  their file (no master key without its commitment, spec §14.6.10), and where only the last line of
  another command is lost, its files are complete. If standard error goes into the same pipe
  (`2>&1 | head -1`), nobody can be told, and the status stays. Windows can report the closed pipe as
  EINVAL (python/cpython#79935), which counts as the same. Any other failure of the output, such as a
  full disk, is one line. Two reviews of the pull request found what the first version of this repair
  had left out: it handled `verify` without `--quiet` only.
- **Pages.** `suite fetch` into a used directory needs `--overwrite`; `load_part` equals `open_task`
  bit for bit only on the platform that wrote the files.
- **No change** of generated data, of a digest or of the public interface.
- **Alternatives:** for the first point the rule of the digests on the whole list of numbers (rejected:
  it would let a changed small number pass beside a large one); `fetch` that accepts equal shared
  files without the option (later: it changes what the command does).

## D-246 · 2026-12-26 · Four macOS jobs on a pull request instead of nine

- **Problem.** The free plan of GitHub runs five macOS jobs at a time (GitHub's page "Actions limits",
  read 2026-12-26). A pull request that changes the package started nine, and the merge of another one
  nine more. Some jobs that got no runner were cancelled without a step, after 15 to 69 minutes in the
  runs of 2026-12-22 to 2026-12-26, among them the required check `Golden (macos-15, Python 3.14,
  highest)`; pull request #19 needed three attempts.
- **What it does not solve.** GitHub itself is short of these machines: "Due to capacity constraints,
  jobs targeting macOS arm64 runners may experience longer queue times" (annotation of run
  52007389947). There all four macOS jobs of pull request #21 were cancelled after 15 to 17 minutes,
  although nothing else was running. Fewer jobs need fewer restarts; they do not make them unnecessary.
- **Decision** (the owner's yes of 2026-12-26). A pull request keeps `golden` and `test-os` on macOS,
  each at both ends of the supported range: every golden snapshot and the whole fast suite. The macOS
  cells of `golden-numpy` (numpy 2.2, 2.3, 2.4) and of `Suite (open)` (both ends) run on pushes to
  `main`, weekly and by hand. Linux and Windows are unchanged, and so are the required checks.
- **What it costs.** A fault that only macOS shows, with a middle numpy release or in the digests of
  the suites, can appear after a merge instead of before it. A merge starts all nine jobs on `main`, but
  not all of them always run: a job without a runner is cancelled there too, until somebody starts it
  again, and GitHub replaces a CI run of `main` that is still waiting by the one of the next merge. The
  gates G2 and G5 of a release need green runs of the tagged commit, so no release passes without all
  nine. `CONTRIBUTING.md` says when to start the jobs on a branch by hand.
- **How.** An `exclude` entry in the two matrices whose value depends on the event; a test counts the
  macOS jobs per event.
- **Alternatives:** `golden-numpy` without macOS everywhere (rejected: it would take back D-243);
  `test-os` after the merge instead (rejected: it is the only job that runs the tests of the command
  line, of the files and of the baselines on macOS); a paid plan (rejected: Pro and Team have the same five macOS jobs).

## D-247 · 2026-12-26 · The leaderboard of `suite-2027.1` opens

- **The owner's part.** On 2026-12-26 the owner said yes to preparing the opening (runbook step 25,
  O7). The opening itself is a second, separate step of the owner: after the merge of the pull request
  "Open the leaderboard" they set `LEADERBOARD_ENABLED` to `true`. Until then nothing but the
  reference rows is scored.
- **Reference rows.** The seven rows of D-170 were fitted with insbench 1.0.0 on the published files of
  all 120 tasks. On `main` at `54bc129` with the wheel 1.0.0 from PyPI, GitHub scored `baseline-null`
  (pull request #22, run 52040793819) and then the other six (#23 to #28, run 52041359766). Their open
  Scores equal those computed before the upload, and the ledger names the SHA-256 of the same files.
- **One row first.** The ledger only grows. A fault of the environment in the first run would have left
  a void event for every entry in it, so the first run had one entry.
- **Time.** The run with six entries took 6.7 minutes: `validate` 2.2 of its limit of 20 minutes,
  `score` 3.1 of 30, of which most rebuilds the 72 hidden tasks. A run with one entry needs about
  as long, so the limits stay.
- **Branches of the entries.** The seven branches held about 190 MB, which every plain `git clone`
  would have loaded; without them a clone is 15 MB. They were deleted after the scoring. GitHub keeps
  the files at `refs/pull/<N>/head`; a file fetched by the commit of an entry equals the original.
- **End of the practice round.** One switch and one suite at a time (D-202), so the practice suite is
  scored no longer. Its two results stay in the ledger, the site does not show them, and the practice
  suites remain for trials on one's own computer. The fallback of "Submission check" is `suite-2027.1`
  again (D-240).
- **X10.** Nobody outside took part in the practice round. The clause of the overview asks for "an
  external participant", not for a suite, so the first outside entry for `suite-2027.1` that needs no
  help of a maintainer meets it. Until then X10 is open.
- **Not tried on GitHub:** a pull request from a fork to this repository. An account cannot fork its own
  repository into itself; the owner could fork it into an organization and send an invalid entry, or
  wait for the first outside entry, whose runs the lead reads. A review ran the unchanged code that
  reads pull requests on those of another public project that came from forks, and found the settings
  of this repository right.
- **Known limits of waiting.** GitHub deletes workflow runs after 90 days. The proof of the check (E504)
  and the place in the queue rest on such a run, so an entry that waits longer needs a new commit. This
  cannot happen before the end of March 2027. The lead lets a deferral in the ledger count as the proof
  before then, together with the later versions of the rules (D-243).
- **Texts ahead of the facts.** The pages for users say that the leaderboard is open. That is true from
  the owner's command after the merge. The roadmap, the checklist and the runbook claim it later, with
  the next pull request (as in D-243).
- **The spread in `L1`.** `family-prior`, `baseline-glm` and `baseline-gam` vary much more over the 12
  hidden worlds of `L1` than over the 8 open ones (0.10, 0.08 and 0.04 against 0.0216, 0.0244 and
  0.0022); `baseline-lightgbm` does not. The lead checked whether worlds with 128-bit seeds, as the
  hidden ones have, differ from those with small seeds: 600 worlds per level at levels 0 and 1, whose
  seeds are the first 16 bytes of the SHA-256 of `diagnostic 2026-12-26 <level> <i>`, `i` = 0 to 599,
  scored on the common sample with the family prior of the worlds 0-99, against the 1000 worlds of
  D-228. Mean and standard deviation: 0.9483 and 0.0432 against 0.9508 and 0.0364 at level 1, 0.9196
  and 0.0355 against 0.9177 and 0.0362 at level 0; Kolmogorov-Smirnov p = 0.93 and 0.75. So the seeds
  are not the cause. Among 400,000 draws of 12 of these 1600 worlds, 0.3 % have a standard deviation that
  rounds to 0.10 or more at level 1, and 2 % one that rounds to 0.07 or more at level 0. The mean linear
  ceiling of the 600 worlds of level 1 is 0.82, against 0.8480 on the open worlds of `L1`. No hidden task
  was built, and nothing was tuned with these worlds.
- **How to submit, read by a newcomer.** An agent that had only the site followed the page up to the
  local commit with a model of its own. The page now says how to correct a scored entry (the same files
  with another name give E405), what a waiting entry looks like, and how to see which name and address a
  commit makes public.
- **Declaration `uses_generator_code`.** The pages Home, Quickstart and Suite tell every visitor how the
  levels are built, so by the letter nobody could have declared `false`. Knowing these pages is not such
  use; the specification, the calibration record and the source code are. This makes the declaration
  clear and changes no limit, so the rules stay 2027.1-r1.
- **Hidden results in documents.** `docs/results/suite-2027.1-hidden.md` and the draft paper quote the
  seven rows in the published precision, with the commit of the ledger. The table on the site counts.
- **Alternatives:** all seven rows in the first run (rejected: see above); keeping the branches
  (rejected: the size of a clone); the practice leaderboard beside the real one (rejected: two switches,
  two tables and one ledger, for a suite whose key is public).

## D-248 · 2026-12-26 · The leaderboard is open

- **The owner's word.** The owner merged the pull request "Open the leaderboard" (#29, `main` at
  `1c646ab`) and then told the lead to open the leaderboard. The lead set `LEADERBOARD_ENABLED` to
  `true` on 2026-12-27 at 03:29 UTC, the evening of 2026-12-26 for the owner.
- **First sweep.** Run 52050764723, started by hand, succeeded. No entry was open, so it ran only the
  jobs "Wheel" and "Validate" and added nothing to the ledger.
- **What this completes.** X13, and with it the stage by the rule of `docs/acceptance.md`. X10 stays
  open: the overview's clause on an external participant is met only when an outside person has
  submitted without help. The preprint is the owner's (runbook step 26).

## D-249 · 2026-12-26 · Long waits and later rules

- **What was wrong.** D-243 and D-247 left two faults of the scoring code for later. Neither has hurt
  an entry: the first cannot show before the end of March 2027, the second not before a second version
  of the rules.
- **Long waits.** GitHub deletes a workflow run after 90 days: that is the setting of this repository
  and the most that GitHub allows a public one. `plan` took two facts from the run of "Submission check":
  that it had run (E504) and the place in the queue. An account with three scored entries can wait 90
  days for its next slot (E501), so its entry could get E504 just before its turn and be closed as stale
  30 days later.
- **The ledger as the proof.** Mode `sweep` writes E501, E502 and a reservation, and with it a `void`,
  only for a head commit that has passed E504. So such an event of the same suite, pull request and
  head commit now stands for the run (`check_proof` in `leaderboard/ledger.py`). No run has to exist and
  no job is looked up; the runs are still listed for the place, and an entry with a proof goes on when
  its runs cannot be read. E503 is decided before the check, E504 says that it is missing, and the
  modes `reference` and `rescore` skip it: their events prove nothing. The age of the account is
  examined as before.
- **The place.** The time of the first such event counts like the time of a run. It is later than the
  run, so nothing changes while the run exists. Afterwards an entry can fall behind others: by little if
  the sweep after its check answered it, by days if the run had waited for an approval or the account for
  the label. Entries that got the event from the same scoring run have the same place, and the lower
  number goes first. So of two entries with the same files that both waited 90 days the copy can go
  first; the specification names this residual (§14.9.11). A `void` head stays behind the others.
- **What stays.** An entry that no scoring run answered with E501, E502 or E900 within 90 days, for
  example because the leaderboard was off, still needs a new commit: nothing shows that its check has
  run. Its comment is the usual one of E504, which speaks of an approval; the pages for participants
  name the case.
- **Abuse.** The proof can only be earned by passing the check, and it holds for one pull request, whose
  author and head repository cannot change. The same head commit in another pull request has to pass the
  check itself, a head that somebody else pushed never gets the proof, and the practice suite proves
  nothing for `suite-2027.1`. Each case has a test.
- **Later rules.** The lock file pins insbench 1.0.0, whose table of rules has only `2027.1-r1`, and
  `validate` looked the version up inside the block that maps every fault of a pull request to E499. A
  later version, even one that only changes a limit, would have rejected every entry, and E499 is final
  for a head commit. The tree before this change did so in a trial with the wheel from PyPI and an
  invented version: two valid entries, two times E499.
- **The table of the leaderboard.** `SCORING` in `leaderboard/ledger.py` holds floor, decimals and power by
  version, and the versions that a rules file may name follow from it. insbench gets the constants, not
  the name of a version that it should know. The version is resolved before the first candidate. If the
  pinned insbench knows it with other constants, or refuses one, the run stops and rejects nobody.
  In the package only two docstrings changed: those of `Rules` and `RULES` spoke of a table of all versions.
  In the same trial both entries were scored, once with the constants of `2027.1-r1` and once with the
  floor -1 and three decimals for the hidden cells (on macOS, `suite-tiny`, the public practice key).
- **Decimals.** The comment and the site printed two and four decimals whatever the rules said. They now
  take them from the version of each record, and "Submission check" scores under the rules file. The
  sort key has one decimal more than the cells, three as before: two keys that differ never look equal.
  A record under a version that the table lacks stops the build of the site, and the error names it.
- **No new version.** The rules in force stay `2027.1-r1`, and no result changes. `leaderboard/README.md`
  ("Changing the rules") lists what a new version touches. The texts that state the floor and the
  decimals in words stay by hand; a test fails when they no longer fit the version in force.
- **Alternatives:** writing the place into every event (rejected: another schema for a ledger that only
  grows, for the order of entries that have all waited 90 days); counting E503 and E504 as well
  (rejected: they show no check); taking the time of an earlier E504 as the place once there is a proof
  (not done: nearer to the run, but a second rule for a rare case); no rank for a row under older
  constants (not done: only `LB_SKIP` leaves one, and a note of the row can say it); taking an old pull
  request without a run and without a proof (rejected: E504 is the approval gate); a release of insbench
  for every version of the rules (rejected: a new environment beside the key for a changed limit); only
  moving the look-up out of the block (rejected: nobody is rejected then, but nobody is scored either).

## D-250 · 2026-12-26 · Figures, the last table and the appendices of the draft preprint

- **The last table.** `reproducibility` was the only pending table of the draft. `make_tables.py` writes
  it from the release record of 1.0.0 (gates G2 and G5, checks L1 to L3), the page Acceptance (X8 and
  X11) and the jobs of spec §14.13.2. The Python and numpy versions of the hidden run (3.12.15 and
  2.5.3) are written in the script: they come from `leaderboard/env/suite-2027.1.txt` at commit
  814fdd4, and that file can get other versions later. The text says what the table does not show: the
  hidden tasks were built again on Linux only, and the cards are not compared, about which
  `insbench suite verify --full` of 1.0.0 complains on macOS (D-244, D-245). No table may be pending
  any more.
- **Four figures,** in `docs/paper/figures/`: the path from a world to a Score, the class ceilings by
  cell, the family prior against the limit of R-FR1, and the frequency Scores of the reference entries
  on the hidden and the open worlds. `docs/paper/make_figures.py` draws them from the generated tables,
  so a chart cannot hold another number than the table beside it. Nothing was measured or fitted for
  them.
- **Why SVG from the standard library.** The same input gives the same bytes on every run, so a test
  can compare the committed files, as it does for the tables. A plotting library would be a new
  dependency, and its output changes with its version. SVG is text: the tests read the position of
  every mark and compare it with the results pages.
- **Print and colour.** A series is told from another by shape or lightness, not by the hue alone, and
  labels are about 8 pt high in the text column of LaTeX.
- **What it costs.** The PDF of LaTeX needs the program `rsvg-convert` from now on. The HTML preview
  needs pandoc only, and a browser can print it to a PDF file.
- **Claims.** The rule `cross-platform` of the must-not-claim list rested on "gate G2 has not run", which
  is no longer true. Two rules take its place: `gates-not-run` and `reproducible-everywhere`. The rules
  now read the words of the figures too. The rules `released` and `pypi` forbade to say that insbench
  is published, which is true since the release (D-244). Three rules take their place: `not-released`,
  `later-release`, which lapses with the next release, and `preprint-published`.
- **Four appendices,** after the references, each with a letter and a link from the text: A the
  notation, B the knobs, C the card, D the acceptance protocols. The tables of B and C come from the
  package. For the knobs the script reads the docstring and the messages with which the package refuses
  a value, and a test tries the limits. A new knob or a new key of the card therefore fails a test until
  the paper has it.
- **What D adds** to the table of the criteria: the steps of a stage, the origin of the thresholds, and
  what did not go as planned (D-028, D-071, D-090, D-098, D-125, D-140, D-217). It says that only
  minutes to a few hours lay between the commit of the thresholds and the run.
- **The first acceptance run of v0.1.** The worlds 1000-1019 were run twice. The first run, on
  2026-12-12, was under the expected-winner criterion (D-028) with `seed` 0; it held at levels 0 to 2
  in 20 of 20 worlds. After the design review of the same day the generator (D-051 to D-056, D-063) and
  the criteria (D-057) were changed, and the same worlds were run again at 3f1a7fd with `seed` =
  `dgp_seed` (D-058). "Run once" in D-057 means this second run. So the worlds were not fresh for the
  present criteria of v0.1, nor for those of v0.2, which were written that evening. The result of the
  first run was found in the text of pull request #2 only. The paper said that the criteria were fixed
  before the worlds were generated; it now tells both runs in Section 5, in Appendix D and in the
  limitations. The page Acceptance and spec §9 say it too, and the page no longer says that the
  benchmark tools refuse every acceptance world (D-155).
- **Statements that a review found wrong** and that rules of the must-not-claim list now keep out: that
  all protocols ran again for 1.0.0 (those of v0.1 to v0.4 did; the rules of family risk were judged
  once), that the tools refuse to tune on acceptance worlds (on 1000-1019 and 2000-2019 the score table
  only warns, D-155), that a card gives the share of the variance of a component (its shares belong to
  model classes, spec §5.6), and that FR1 rests on the code alone (it gets the true total).
- **Tables have numbers.** Every table has a caption, an identifier and a link with its number, like the
  figures. Subsections have identifiers too. The metadata block makes the cells smaller, for HTML and
  for LaTeX: three tables lost their last column in a printed PDF, and in LaTeX cells ran into each
  other.
- **Names.** Figure 3 calls its rows "Level 0" to "Level 4", because `L0` to `L4` are cells with other
  worlds. The "second line" of spec §14.3.3 is the "estimated reach of the code" in the paper. Appendix
  A joins the entries of the leaderboard with their classes.
- **The abstract** went from 437 to 273 words. The two rules, the standard error at level 3 and the
  dropped family are in the text only.
- **One meaning for a symbol.** The list of symbols showed four with two meanings, and some that were
  used before they were explained. The hash of a descriptor is now $d$ and not $h$; the fields of the
  HMAC are $x_1$ to $x_k$ and not $f$; the function $h$ has the arguments $a$ and $b$ and not $\mu$; the
  power of the Tweedie deviance has no letter, because $p$ is the $p$-value. The specification keeps its
  own letters. The local checks L1 to L3 of the release record are "local 1" to "local 3" in the paper,
  where `L1` to `L3` are cells. Tests keep the list complete.
- **Alternatives:** matplotlib (rejected: see above); PNG or PDF files (rejected: larger, and no test can
  read a number from them); a chart of the wider family (rejected: its two tables carry the point, and
  four figures are enough); hidden and open Scores in two figures (rejected: the reader has to compare
  them); a table of the knobs typed by hand (rejected: it would drift from the package); the appendices
  before the references (rejected: a reader looks for the references right after the text); every key of
  the card down to the last level (rejected: spec §13.11 has them).

## D-251 · 2026-12-26 · Release 1.0.1

Amended by D-252 (2026-12-27): the merge of the repair gets the tag, not the release merge.

- **Why.** The owner said yes to 1.0.1 on 2026-12-26. In 1.0.0 `insbench suite verify --full` reports
  `card.json: float floats` for 40 of the 48 open tasks of `suite-2027.1` on macOS although the files
  are right, and a closed output pipe is reported as an unreadable directory (D-245).
- **What is in the package.** Besides the version only `insbench/suite/_cli.py`, `_files.py` and
  `_manifest.py` differ from 1.0.0, and docstrings in `_scoring.py`. No generated value, Score or public
  name changes. The other lines of the changelog are about the repository: the leaderboard with its
  scoring code (D-249), the checks on GitHub (D-246) and the draft preprint (D-250).
- **Scoring stays with 1.0.0.** The scoring environment keeps the wheel 1.0.0, pinned by hash (D-244).
  Its Scores equal those of 1.0.1, and nothing new runs beside the key. So "Suite (hidden)" in mode
  `verify`, half of gate G5, says nothing about 1.0.1 itself. The golden tests on three systems and
  "Suite (open)" do: they regenerate the data with the code of the release.
- **Checked before the pull request**, on macOS arm64 with Python 3.14, on the published archives:
  `verify --full` of the 48 open tasks reports 40 mismatches with the wheel 1.0.0 from PyPI, all
  `card.json: float floats`, and none with the wheel 1.0.1 built from this tree.
- **Writing the files of the suite** stays with 1.0.0 (D-164): 1.0.1 verifies `suite-2027.1`, but
  `insbench suite build` refuses to write its files, as the page "Suite" says.
- **Runbook.** The steps of a release without a new suite have their own section. Every gate runs again
  on the release merge, which is the tagged commit.
- **The preprint** stays a draft of 1.0.0: its numbers were measured with that version. It now says that
  the false report of `verify --full` is repaired in 1.0.1.
- **Alternatives:** waiting for more changes (rejected: the false report hits everybody who runs the
  full check of the published files on a Mac); the scoring environment with 1.0.1 (rejected: no gain,
  and a new wheel beside the key); 1.1.0 (rejected: repairs only, `docs/stability.md`).

## D-252 · 2026-12-27 · Chance matches in the rehearsal, repaired before the tag of 1.0.1

- **What happened.** The weekly run 52067985188 on the merge of "Release 1.0.1" (`7155f43`) had one
  failed test in the job `slow`: the rehearsal on `suite-practice` reported "4 leaks", the first in
  `clean_policies.csv.gz` of L4T-O01, "a value of pp_true of L4T-H01". All other tests of the job
  passed, with both tests of the D-071 criterion, and so did the jobs `v03` and `v04`.
- **Nothing had leaked.** The number is `aux_09` = -0.28236990692711483 of policy 150961, a noise
  covariate of an open task, made without the key and negative, which no premium is. The true pure
  premium it resembles is 282.3699069271 and further digits, in another world and a thousand times
  as large. The search compares the first 15 digits without sign and decimal point (D-222). The
  number is in two files of the task, and the release directory holds each of them twice, as a file
  and in an archive.
- **Why only now.** Hidden true values are not rounded, and their last digits depend on the machine:
  between Python for arm64 and Python for x86-64 on the same Mac those of the six hidden practice
  tasks differ by up to about 1e-13 (relative). This match needs a shift of about 1.4e-14. In both of
  these builds digits 14 and 15 differ and the search finds nothing; the weekly runs of 2026-12-23
  and 2026-12-25 ran the same test and found nothing either. The value on the runner that failed was
  not seen, because the rehearsal prints no true value: the pair was found by comparing all numbers
  (below). With this one true value moved by 1.6e-14 on the Mac, the old search reports 4 leaks with
  the same first one, and the repaired search none.
- **All pairs.** The 28.7 million numbers with at least 10 digits in all files of the release directory
  were compared with the 720,000 hidden true values of the suite in both builds. Two pairs are closer
  than 2e-14: the one above, and `aux_03` = -1.611832612737678 of policy 6555 of L3-H01 against a true
  claim amount of L2-H01, 1611.8326127376 and further digits. The second has made no run fail so far; a
  shift of 6.4e-15 is enough for it, and the values of that column differ by up to 7e-15 between the two
  builds. The next pairs are at 1.8e-13, against the same column of L2-H01, and at 3.3e-13, against the
  pure premium of L1-H01, whose values differ by 5e-15. They are too far apart to meet. The suite is
  frozen, so no new number appears.
- **The repair.** Inside the release directory, and only there, the search leaves out a number that
  begins like one of these two: minus sign, position of the decimal point and the first 14 digits
  (`_COINCIDENCES` in `leaderboard/rehearsal.py`). The whole text of the number would be too narrow,
  because its last digit depends on the machine as well. The 15 digits and every other part of the
  search stay as they are. The true values themselves are still found, with and without a minus sign,
  and so is a leak elsewhere in the same line (a test). In the source each number stands in two parts,
  because the rehearsal searches its own source too.
- **A review found the second pair.** The first version of this repair compared the open tasks only and
  left out one number. Two independent reviewers found the published files of the hidden tasks missing
  in that comparison.
- **The tag moves to the repair.** By the rule of D-235 every gate runs again on the merge of this
  repair, which becomes the tagged commit of 1.0.1. Nothing in the package changes, only the README
  that PyPI shows. The repair takes two texts along: the changelog of 1.0.1 did not say that
  `insbench suite build` writes the files of `suite-2027.1` only with 1.0.0 (D-164), and the README
  did not name the results on the hidden tasks.
- **Alternatives:** running the job again until it is green (rejected: the machine decides, and the
  next release would meet it again); 14 or 16 digits instead of 15 (rejected: it changes the search
  for every number, and 14 would find this one on more machines); leaving out all negative numbers
  (rejected: a true value with the sign turned would pass); comparing the size as well (rejected: a
  true value in thousands would pass); rounding the true values (rejected: it changes what scoring
  uses).
