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

- **Decision:** step functions in `nonlin` are controlled by a new knob
  `step_share` (variance share of steps within `nonlin`): 0 at level 1, 0.3 at
  level 2. Spline knots of the DGP are random per world and do not coincide with
  the knots of `PoissonGAM`.
- **Rationale:** steps favour tree models, which contradicts "GAM wins at level
  1"; aligned knots would rig the GAM win.

## D-023 · 2026-10-08 · Pre-registered acceptance worlds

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
