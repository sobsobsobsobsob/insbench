# Scope and known limitations

This page is the single home of the scope statements and known limitations of insbench 1.x
(D-177, D-180): the README, the [API reference](api/index.md) and the preprint link here. It
carries one sentence for every open item of the specification whose status at the freeze is
*frozen*, *deferred to 1.x, additive* or *post-1.0 track* (spec §14.12, which keeps the full
table with the row numbers used below). Items that a decision answered are documented on the
page of that decision: [Stability](stability.md), [Suite](suite.md),
[Leaderboard rules](leaderboard/rules.md) and [Acceptance](acceptance.md).

The statuses mean:

- **Frozen.** The behaviour, data or constant of 1.0 stays in every 1.x release (the owner's
  freeze decision of 2026-12-17, D-177). Another choice needs a new major version and a new
  suite ([Stability](stability.md)).
- **Deferred to 1.x, additive.** Not in 1.0. It may come in a minor release only as an addition
  that leaves every output of 1.0 unchanged: a knob off by default, a new value of a knob, a new
  function, class, field, diagnostic or split kind, or a new test. For a baseline model or
  `coefficient_recovery` it also covers a change of behaviour or defaults, which the contract
  allows in a minor release (baseline numbers are results, not data).
- **Post-1.0 track.** Outside insbench 1.x: a separate later track.

insbench generates **synthetic** data. No generated number describes a real insurer, portfolio or
tariff. The only sourced figures about a real portfolio in the documentation are the aggregates of
freMTPL2, a public French data set, which [Calibration](calibration.md) lists with their source.

## Errata

None at 1.0.0. A bug in the generator whose fix would change data is not fixed within a major
version: it is listed here, a fix may be offered through a knob that is off by default, and a
fix on the default path is 2.0.0 and starts a new suite ([Stability](stability.md#generated-data)).

## The family of worlds is public

**Hidden seeds hide the world, not the family.** The generator is open source. Anyone can read in
the code which effects a level has, their shapes, the eight interaction pairs it draws from and
every distribution, and can build any number of other worlds of the same level. A method can use
this on the hidden tasks. No technical measure prevents it: the rules ask for declarations
(`uses_generator_code`, `uses_other_worlds`), and tracks are declared, not verified
([Rules](leaderboard/rules.md)).

**How much it is worth.** The statistic FR1 (spec §14.3) is the mean Score of a prediction that
uses the generator code and the features of the task but none of its claims; only its total is set
to the true one. A Score below 0 counts as 0. A level passes the rule R-FR1 if FR1 is at
least 0.08 below the best fitted baseline. The registered test on 1,000 worlds per level (W3,
D-228; baselines on the tuning worlds 0–19, 200,000 policies) gives:

| Level | FR1 | Best fitted baseline | Limit (baseline − 0.08) | R-FR1 |
| --- | --- | --- | --- | --- |
| 0 | 0.9177 | 0.9886 (`PoissonGLM`) | 0.9086 | fails |
| 1 | 0.9508 | 0.9786 (`PoissonGAM`) | 0.8986 | fails |
| 2 | 0.7338 | 0.8907 (`LightGBMPoisson`) | 0.8107 | holds |
| 3 | 0.6225 | 0.7555 (`LightGBMPoisson`) | 0.6755 | holds |
| 4 | 0.6393 | 0.6597 (`LightGBMPoisson`) | 0.5797 | fails |

At level 4 this comparison favours the prior: FR1 is computed on the clean features and the true
total, while the baselines read the published, defective records. The reference entry
`family-prior`, which reads the published records too, has 0.53 in the cell `L4`, and the best
baseline 0.67 ([Results](results/index.md)). The rule was fixed this way before the run.

**With the claims of the task it is worth more.** A second statistic, FR2, takes a model that
learns the shapes of the pair effects from 80 other worlds of the public generator and their
strengths from the training claims of the task. FR2 is its mean Score minus that of the best
fitted baseline; the rule R-FR2 asks for at most −0.02. On the tuning worlds 0–19 (D-229):

| Level | Model with the pair effects of other worlds | Best fitted baseline | FR2 | Worlds in which it wins | R-FR2 on the tuning worlds |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.9267 | 0.9886 | −0.0620 | 0 of 20 | holds |
| 1 | 0.9439 | 0.9786 | −0.0347 | 0 of 20 | holds |
| 2 | 0.9130 | 0.8907 | 0.0223 | 19 of 20 | fails |
| 3 | 0.7572 | 0.7555 | 0.0017 | 11 of 20 | fails |
| 4 | 0.6339 | 0.6597 | −0.0258 | 1 of 20 | holds |

At level 2 this model beats every baseline of the package. Levels 0 and 1 have no pair effects,
so there it cannot show such a gain. A better use of the code may reach more: an estimated
ceiling for models that use the main directions of 99 other worlds is 0.92 at level 2, 0.77 at
level 3 and 0.77 at level 4 *(prov.: it rests on an assumed cost of 0.00025 per parameter, and no
model has reached it)*.

A cell of the suite carries the mark `family-informative` when one of the two rules fails: R-FR1
in the registered test, or R-FR2 on the open tasks of the suite. **All six cells of
`suite-2027.1` carry it**: `L0`, `L1`, `L4` and `L4T` fail R-FR1, `L2` and `L3` fail R-FR2 (D-234;
[Acceptance](acceptance.md)). A high Score can come from knowledge of the generator instead of the
data, in every cell. The mark changes no Score and no ranking. The reference entries
`family-prior` and `family-dictionary` show what such knowledge is worth
([Results](results/index.md)).

**A wider family was tried and not adopted.** Stage v1.0 tried worlds that also draw which
features act, the shapes of the effects and the interacting pairs. After the second and last tuning
pass such worlds missed their criteria at levels 0, 1 and 4, met them at level 2, and were not
measured completely at level 3. The no-go rule fixed before the runs then applied, because it
needs level 0 (D-217; spec §14.2 has the numbers). insbench 1.0 has one family. This has a cost:
in the wider family FR2 was 0.01 to 0.02 lower at levels 2 to 4, although it failed R-FR2 at
levels 2 and 3 too (D-229).

## Constants without a source

**Every constant of the generator without a source has the status `frozen, no source`.** No
constant of the generator is estimated from a portfolio except the freMTPL2 aggregates of
D-132; the targets of §4, the anchors of §5.3, the level presets, the young-driver × power
prior of §5.4 (D-054) and the exaggerated driver-age U of level 1 (D-053) are design choices
with the status `frozen, no source` (row 1). [Calibration](calibration.md) lists every such
constant with its value, where it lives in the code and what it controls; the rows below name
the groups (rows 14, 19, 31, 57 and 59).

No practising actuary has reviewed the constants, the presets or the realism of the
portfolios; the freeze takes them as design choices. A change that such a review suggests needs
a new major version or a knob that is off by default.

## Frozen for insbench 1.x

### Truth, worlds and the generator

- **λ off the reference sample** (row 2). The truth is normalised on the reference sample R;
  outside the region R covers, λ is finite and positive but not bounded by its range on R:
  at level 2 a corner of the feature box reaches 65.1 claims a year against 1.32 on R.
- **Subnormal `frailty_var`** (row 9). A positive `frailty_var` below the smallest normal float
  is raised to it, not rejected (spec §5.5).
- **Memory with many noise features** (row 10). The budget of 10 s and 2 GB at 1 000 000
  policies holds for the level presets; with `n_noise_features` 200 the sampling of the noise
  columns alone needs about 1.9 GB there, and about 1.6 GB more when `missing_rate` > 0.
- **The saturation of `nonlin`** (D-027, approved with the owner's revision of 2026-12-12).
  Every standardised summand of `nonlin` is saturated by 3·tanh(v/3); this is part of the
  generator and is frozen.
- **The driver-age U of level 1** (D-053). It is exaggerated on purpose: about 4.9 at age 20 and
  4.8 at age 90 against the minimum (medians over `dgp_seed` 0–99; range 2.9–9.2 at age 90). It is a property of
  the benchmark, so that non-linear shapes carry a measurable share of the attainable Score; it
  is not a calibration claim.
- **`bonus_malus` and `vehicle_brand`** (D-055). They are not paired across
  `dependence_strength`; pairing them changes data under an override that 1.0 accepts, so it
  cannot come in 1.x.

### Severity

- **`target_sev` is a unit** (row 14). `target_sev` = 2 000 is a unit, not a calibrated mean
  claim: doubling it doubles every amount, `mu_true` and `pp_true` and leaves every Score
  unchanged up to rounding; the severity anchors and the body shapes (coefficient of variation
  1, D-066) are frozen, and shape knobs κ and σ could come only off by default (D-066).
- **Aligned relativities** (row 15). Frequency and severity relativities share five of six
  directions and the shape anchors (D-065): corr(log λ, log `mu_true`) over policies has
  medians 0.71, 0.73 and 0.54 at levels 0, 1 and 2; there is no target for it (`not
  calibrated`).
- **The tail index** (row 17). The range of `tail_alpha` stays (1, 20]: with `tail_alpha` ≤ 2
  the claim amounts have infinite variance, severity Scores are unstable and severity recovery
  is refused.
- **Inflation at the claim time** (row 48). An amount is inflated at the exact claim time within
  its day, so it is not a function of the published claim date alone; the difference is below
  ι/365 in log.

### Vehicle models and postcodes (level 3)

- **Constants of D-091** (row 19). The constants of D-091 (the Zipf exponent 1, the Webster
  allocation and the model count; the copula ρ 0.95, the size tilt 0.5, the Matérn 3/2 family,
  the nugget 0.1, `spatial_range` 0.15 and `n_postcodes` 2000; the two hc weights; the drift
  rates, κ and the inflation settings of §12.8 and §12.12) have the status `frozen, no source`.
- **Centring within the brand** (row 20). The effect of a vehicle model is centred within its
  brand with policy weights, so the spread of the effects depends on the rank of the model (for
  B12 at 400 models the sd of the model effect is about 0.69 for rank 001 and 1.11 for rank 006).
- **No hc interaction** (row 21). The vehicle model depends on the brand only, and no
  interaction term involves a vehicle model or a postcode.
- **Independent hc effects** (row 22). The hc effects of the frequency and the severity are
  independent draws (D-108); a correlated severity effect has no source.
- **L3.1** (row 23). L3.1 certifies learnability only (the flat GLM scores 0.55 lower,
  the median over the acceptance worlds); L3.2 carries the information (spec §12.12). The criterion is kept as run.
- **The nugget** (row 27). The postcode field has a nugget of 0.1; a world whose field fails its
  positive-definiteness guard raises `WorldError` (spec §12.5). The periodised Matérn field is
  not adopted.
- **`LightGBMPoisson` and the hc features** (row 35). `LightGBMPoisson` encodes the hc features
  as integer codes in category order (spec §12.10), so its ranking at level 3 is a result about
  that encoding, not about the model class; published results say so.
- **Two regression engines** (row 45). Flat GLMs with `vehicle_model` or `postcode` columns use
  insbench's sparse Newton engine, the others statsmodels; the two handle rank deficiency and
  the zero-claim warning differently (D-099), and the Poisson regressions are not moved to one
  engine.
- **The reference level of a flat hc block** (row 49). The reference level of a flat hc block
  is chosen among the levels with training claims (spec §12.10), so it depends on the claims of
  the training part.

### Time and drift

- **Thresholds of the drift tuning rule** (row 31). The screen threshold 0.02 and the
  confirmation at 4 sd of the paired difference are the record of the drift tuning rule (D-091,
  D-125), in no preset, with the status `frozen, no source`.
- **κ = −0.12** (row 32). κ = −0.12 (D-107, D-125) is a stress setting chosen by the tuning
  rule, not an estimate of a real trend: at `concept_drift` 1 the frequency level falls to about
  0.49 of its start over the horizon, and at level 4 (`concept_drift` 0.25) by 0.03 a year in
  log (D-139). It comes from a continuation of the pre-registered candidate list after the list
  was exhausted.
- **Stress settings and the reference date** (row 36). ξ = ζ = 1 are stress settings, not
  realistic trends; `target_freq`, s, `target_sev` and the reference statistics describe the
  portfolio at `ORIGIN` (the start of the window), not the drifting portfolio.
- **s and `target_freq` under concept drift** (row 37). Under concept drift s holds exactly on
  R at τ = 0 and τ = T, and `target_freq` at τ = 0; between them the sd of log λ dips and the
  R-mean has a Jensen term, both stored in the card (spec §12.8).
- **The driver-age valley under drift** (row 38). The driver-age valley stays unimodal under
  concept drift empirically, not by construction.
- **365-day years** (row 40). A year has 365 days and a leap day is a label: a 365-day policy
  that starts on 2024-01-01 ends on 2024-12-30.

### Data defects (level 4)

- **`full_term`** (row 57). `full_term` has no source and carries most of the recorded excess
  exposure (an expected excess of about 101.85 ε days per policy at `full_year_share` 0.25),
  while ε is matched on the share of records above 1 only.
- **Constants of D-132** (row 59). The constants of D-132, every level-4 value (spec §13.10)
  and the thresholds of the level-4 tuning rule have the status `frozen, no source`; the
  freMTPL2 aggregates of D-132 are the sourced numbers.
- **Level 4 is a stress test** (D-139, D-140). The level-4 rates `missing_rate` 0.10 (at the cap
  of the candidate list) and `error_rate` 0.045 make level 4 a stress test of robustness, not a
  portrait of real data quality: 40.5 % of its records have a missing value (`dgp_seed` 0,
  `seed` 0, 200 000 policies) and 4.5 % of the eligible cells are selected for an input error in
  expectation.
- **Missing rates under covariate drift** (row 60). Under covariate drift the realised MAR and
  MNAR shares move away from `missing_rate` (up to about +3.4 % and −6 % relative at ξ = 1); the
  card reports the achieved shares.
- **MAR given the clean anchors** (row 61). MAR reads the clean anchors: with `error_rate` > 0
  it is "MAR given the clean anchors", not MAR in the observed data.
- **The `history` block** (row 62). The `history` block, a missing bonus-malus, is the least
  realistic source of missing values and is kept.
- **Visible copies** (row 64). A copy has the id 10⁹ + `policy_id` and no claims, so copies can
  be told by their ids; input errors and duplicates do not depend on the features. Re-keyed
  copies (a second id space) would be a new contract.

## Deferred to 1.x, additive

### Evaluation and ceilings

- **Three-way structure** (row 3). At `interaction_order` 3, which no level preset uses, no
  computed ceiling separates pairwise from three-way structure; such a ceiling may be added in a
  minor release.
- **λ = 0 and zero exposure** (row 6). `evaluate` rejects λ = 0 and zero exposure, which no world
  of 1.0 produces (the artefacts of level 4 only enlarge the exposure); a rule for deciles
  without expected claims comes only with a knob that can produce them.
- **Ceilings of the severity and the pure premium** (row 16). Class ceilings exist for the
  frequency only; linear and additive ceilings of the severity and the pure premium may be
  added in a minor release.
- **A ceiling of the hc structure** (row 24). Level 3 is certified by L3.3 on R; a public
  diagnostic of the hc structure (a ceiling with nested indicators of the hc features, or a
  field `additive_coarse`) may be added in a minor release.
- **A ceiling of the observed data** (row 52). The class ceilings use the clean features and
  the clean exposure (spec §13.8); an observed additive ceiling or the missing-data ceiling of
  spec §11 may be offered as a diagnostic in a minor release.
- **The frequency check of level 4** (row 68). The level-4 frequency check compares the claim
  draw with the period truth, not the calibration of β₀; a β₀ check (the τ = 0 truth on R
  against `target_freq`) may be added as a test.

### Baseline models

- **`PoissonGAM` on few policies** (row 11). On a few thousand policies `PoissonGAM` warns in
  about a third of worlds that the estimate may not exist; fewer knots when there are few
  claims, and a NaN covariance that makes `coefficient_recovery` refuse such a fit, may come in
  a minor release.
- **`LightGBMTweedie` on small samples** (row 18). `LightGBMTweedie` uses the hyperparameters of
  `LightGBMPoisson` and overfits below about 100 000 policies (median Score −5.25, −3.12 and
  −10.05 at 10 000 policies at levels 0, 1 and 2); do not use it as a small-sample reference.
  Hyperparameters of its own may come in a minor release, listed under "Baseline results" in the
  changelog.
- **The Wald test with hc columns at weight 0** (row 25). On a task with hc columns at weight 0,
  `coefficient_recovery` includes up to about 2 400 sparse indicator columns with true value 0,
  and the size of its Wald test there is not measured; a refusal of such tasks may come in a
  minor release.
- **The cost of `PoissonGLMM`** (row 28). `n_postcodes` is at most 5000 because `PoissonGLMM`
  costs about p³ per outer iteration and `eigvalsh` of the grid Laplacian takes about 10 s at
  the cap; a wider range needs block elimination or selected inversion and may come in a minor
  release.
- **A separated fixed part in `PoissonGLMM`** (D-117). On a separated or near-singular fixed part
  `PoissonGLMM` can return a fit marked converged with an absurd Score (−6.03e109 was observed);
  a refusal is a baseline behaviour that a minor release may add.
- **No time-aware baseline** (row 43). No baseline uses the date; a time-aware baseline (for
  example a GLM with a date trend) may be added in a minor release.
- **A BYM model** (row 46). `PoissonGLMM` uses a Leroux prior, which cannot represent a smooth
  field plus a nugget; a BYM-type model may be added in a minor release.
- **No severity baseline with hc features** (row 47). The severity truth has hc components
  (D-108), but no severity baseline models them (`GammaGLM` ignores the columns); a penalised
  gamma model may be added in a minor release.
- **An hc column missing on every training row with claims** (D-147). It gets an all-ones
  indicator, collinear with the intercept, and the flat engine reports a singular design; spec
  §13.9 does not cover it, and it is unlikely at any rate on offer. A rule may come in a minor
  release.
- **Silent imputation** (row 65). The baselines always impute missing values (D-127); a strict
  option, an argument whose default keeps imputation, may be added in a minor release.

### Generator, time and defects

- **Python 3.15** (row 12). The verified environments are CPython 3.11–3.14 (D-176, D-181);
  Python 3.15 enters CI when numpy, scipy and pandas publish wheels for it, and the verified
  environments only through a release.
- **Nesting in `World.lambda_true`** (row 26). `World` is internal (D-175): `World.lambda_true`
  gives a λ also to a vehicle model under another brand or a postcode outside the policy's
  region; a check that raises `ValueError` may be added in any release.
- **No severity concept drift** (row 41). Concept drift acts on the frequency only; the severity
  changes over time through `inflation` alone. Severity concept drift could come only as a new
  knob off by default (tied to `concept_drift` it would change level 4).
- **Split by calendar exposure** (row 42). The out-of-time split is by start date (underwriting
  cohort); a split by calendar exposure changes the exposure and the dataset identity and could
  come only as a new split kind.
- **Cancellations** (row 50). Exposure does not depend on the features: mid-term cancellation
  and feature-dependent inception are not modelled in 1.0. The recorded design of spec §11
  (bit-identical at rate 0) may come in a minor release as a knob off by default, under a name
  chosen then (D-128).
- **Claim-level defects** (row 53). Defects affect the policy records only; claim amounts, claim
  dates and the claims table are always clean. Amount and date errors could come as a knob off
  by default; duplicated claim rows and counts that disagree with the claims table break the
  `Dataset` contract and need a major version.
- **Malformed labels** (row 54). Labels are always valid categories with their published dtypes:
  malformed labels test string normalisation, which the baselines refuse, and are not
  generated; a stress form would need a knob of its own.
- **Gross keying typos** (row 55). No value leaves its logical range (D-137); gross keying typos
  could come only with a knob of their own, off by default.
- **Exposure artefacts only enlarge** (row 56). The recorded exposure is never below the clean
  exposure; shrinking forms need a relaxed period check of `Dataset` and a rule for zero
  exposure (row 6).
- **MNAR on λ** (row 58). Missing values never depend on λ, the claims or the frailty;
  missingness driven by λ would be a fourth value of `missing_mechanism`.
- **No `Task.defects`** (row 66). Defects are found by comparing a dataset with
  `Task.clean_data`; a `Task.defects` computed that way may be added in a minor release.
- **Large golden files** (D-049). The golden level-2 files of the test suite are 1.26 MB each;
  they may be shrunk in a later release, and no generated data depend on it.

## Post-1.0 track

- **Renewals** (row 51). insbench 1.x has one period per policy and no policyholder history;
  renewals belong to a later experience-rating track (D-128). The analysis of spec §11, with its
  note to D-087, is kept as the record.

## Not in insbench 1.0

Besides the items above (spec §14 and §14.12.8):

- a review of the generator by practising actuaries (none took place);
- more calibration on published aggregates: the freeze declined it (O6, D-177), so it can come
  only with a new major version and a new suite;
- learning curves on the cells of a suite (a cell has one size, 200 000 policies; `benchmarks/learning_curves.py`
  computes curves over the number of policies for levels 0–4);
- baseline results on the hidden cells of a suite: they came after the release, and the
  [leaderboard](leaderboard/index.md) shows them as reference rows;
- enforcement of the blind track: tracks are declared, not verified (D-170);
- a wider family of worlds: it was tried and not adopted
  ([The family of worlds is public](#the-family-of-worlds-is-public), D-217).

## Readings confirmed by the freeze

Two readings of earlier decisions are confirmed by the owner's freeze decision of 2026-12-17
(D-177):

- the postcode, drawn by a Gaussian construction on the latent normal of `density`, is a fixed
  conditional distribution in the feature DAG, so "without copulas" stands: no copula is fitted
  to data (D-095);
- the noise sd of the tuning rules is measured on `dgp_seed` 0 with `seed` 1–20, because worlds
  that share `seed` 0 share their portfolio and cannot measure sample noise (D-107, also used by
  the level-4 rule of D-140).
