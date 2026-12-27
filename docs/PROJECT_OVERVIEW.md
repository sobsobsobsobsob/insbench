# insbench -- Project Overview for the AI agent

Oct 8, 2026 · @InsaneDeveloper

> **Revisions of 2026-10-08** (agreed with the owner after the analysis of stage v0.0): the key of a random stream includes the domain (world/sample), seeds are limited to 2¹²⁸, invariant 1 accounts for the numpy version, Python ≥ 3.11, the components of η are orthogonalised, λ is not rounded, exposure is in days, new knobs `full_year_share` and `step_share`, Score is computed relative to the best constant, coefficient recovery is checked with a joint Wald test. Reasons are in `docs/decisions.md` (D-0xx), the mathematics in `docs/spec.md`.

> **Revisions of 2026-12-12** (approved by the owner after the design review of v0.1): the overview is in English; `lin` and `nonlin` are no longer orthogonalised, so the weights are nominal and the shares of the components are measured (D-016 now applies to `inter` only); main effects are monotone or U-shaped with guaranteed directions; interaction terms have random signs; the reference sample and the marginals of the features do not depend on `dependence_strength`; levels are defined by class ceilings instead of an expected winner, and baseline rankings are reported as results with learning curves. After the review of the revision, `inter` is residualised only on the additive functions of the features of its own terms (D-063), approved by the owner on 2026-12-12. Reasons are in `docs/decisions.md`, the mathematics in `docs/spec.md`.

> **Revisions of 2026-12-15** (owner decisions for v0.3): two nominal weight knobs `vehicle_model_weight` and `postcode_weight` next to the unchanged three-entry `weights`, and the reference sample gains the vehicle-model and postcode columns only when their weight is positive (D-084); the level-3 acceptance criteria (D-085); start and claim dates are always generated and kept outside `X`, and under concept drift or inflation the truth is a period average, which amends hard invariant 4 (D-086); renewals and cancellations are deferred (D-087); a public `postcode_table` (D-088); the flat `PoissonGLM`, a new `PoissonGLMM` and an unchanged `GammaGLM` (D-089); fresh acceptance worlds `dgp_seed` 2000–2019 for v0.3 (D-090); constants without a source are provisional (D-091). Reasons are in `docs/decisions.md`, the mathematics in `docs/spec.md`, §12.

> **Revisions of 2026-12-16** (owner decisions for v0.4): data defects are an observation layer after the claims; `Task.data` and both split parts hold the observed records, the split is decided on policies and a test part holds only original records, while `evaluate`, `evaluate_severity`, `evaluate_pure_premium`, `truth` and `ceilings` use the clean exposure, counts and truth by policy; a new public `Task.clean_data(on)`, the command line writes `policies_clean` when a defect knob is positive, and the card gains `corruption` (schema 4) (D-126); the baselines handle missing values, invalid values and a recorded exposure above 1 internally, by rules that act only on a defect, so their results on data without defects stay those of v0.3 (D-127); renewals and cancellations are deferred again, renewals to a post-1.0 experience-rating track (D-128, amending D-087 in timing only); the v0.4 acceptance criteria and fresh acceptance worlds `dgp_seed` 3000–3019 (D-129); duplicates are zero-claim copies with offset ids (D-130); a new knob `exposure_error_rate`, and the recorded exposure of the observed data may exceed 1, up to 448/365, which amends the exposure property while the clean exposure stays in (0, 1\] (D-131); freMTPL2 aggregates computed locally are calibration sources, and every other new constant of v0.4 is provisional (D-132, extending D-091). No hard invariant changes. Reasons are in `docs/decisions.md`, the mathematics in `docs/spec.md`, §13.

> **Revisions of 2026-12-17** (owner decisions for v1.0): the widening of the structural randomisation is a new knob `world_structure`, off by default (`"narrow"`, the family of v0.1–v0.4, so levels 0–4 stay bit-identical); `"wide"` is used only at a level that passes its level criteria on fresh acceptance worlds `dgp_seed` 4000–4019, what the generator family alone predicts is measured on the family worlds 10000–10999, and the leaderboard has blind and open tracks by declaration, with the mark `family-informative` on a cell where knowledge of the family helps (D-170 to D-174); the public interface at 1.0, breaking changes included: `insbench.__all__` gains `evaluate`, `evaluate_severity`, `evaluate_pure_premium`, `Calibration`, `WorldError` and `ReproducibilityWarning`, `Dataset` gains `from_frame` and its `claim_count` may be `None` (an unlabelled part), the prediction is positional-only in `Task.evaluate`, `Task.evaluate_severity` and `Task.evaluate_pure_premium`, `Null.rate` is removed, the LightGBM `params` become `hyperparameters`, the package `insbench.suite` and the command `insbench suite` are provisional, the card has schema 5, and every module other than `insbench` and `insbench.baselines` is internal (D-175); the sample streams of hidden suite tasks are keyed by HMAC-SHA-256, which amends hard invariant 2, and the test part of a hidden world publishes the start date with the features and the exposure (D-160, D-161); the master key from which the hidden seeds derive is an environment secret of GitHub Actions plus one offline copy held by the owner, scoring is unattended in Actions, the ledger is on the branch `leaderboard-data` and the site on GitHub Pages (D-165, D-186); levels 0–4 are frozen as they are: every constant without a source has the status "frozen, no source" in `docs/calibration.md`, and the readings of D-095 and D-107 are confirmed (D-177); the leaderboard rules `2027.1-r1`, with the prediction files licensed by the submitter under CC0-1.0 (D-167); the D-071 criterion "Severity coefficients" runs on 1,000,000 policies, in the worlds 1000–1019 and in twenty fresh pre-registered level-0 worlds `dgp_seed` 5000–5019 (D-179); the owner repairs the billing of CI, and the repository stays private until `1.0.0rc1` and becomes public at rc1 (D-185). Reasons are in `docs/decisions.md`, the mathematics in `docs/spec.md`, §14.

> **Revision of 2026-12-22** (D-217): the knob `world_structure` and its value `"wide"` were tried and not adopted. After the second and last tuning pass level 0 did not pass its criteria on the tuning worlds, so the no-go rule that the owner approved on 2026-12-17 applied. The knob is removed, the card stays at schema 4, and levels 0–4 stay the one family of v0.1–v0.4. The tracks, the family worlds 10000–10999 and the mark `family-informative` stay. The worlds 4000–4019 were never built. The numbers are in `docs/spec.md`, §14.2.

## How to use this document

This document is the single source of requirements for the insbench project. The agent implements it in stages, following the section "Roadmap and acceptance criteria"; the human makes decisions and accepts stages.

- **Agent's role:** lead developer of a Python library. Writes the code, tests, documentation and stage reports.
- **Human's role:** product owner. Answers open questions, confirms public actions, accepts stages.
- **Priority on conflict:** the human's explicit instructions in the current session → the section "Hard invariants" → the rest of the document → the agent's decisions recorded in `docs/decisions.md`.
- **Keywords:** "must" means mandatory; "should" is the default, and a deviation is recorded in the decision log with its reason; "may" is at the agent's discretion.
- **Living document:** if the implementation shows that the specification is wrong, the agent does not deviate silently but proposes a change to the human.
- **Where to keep it:** export to Markdown as `docs/PROJECT_OVERVIEW.md` in the repository root and link it from `AGENTS.md`.

## Mission and scope

insbench is a Python library that generates synthetic insurance datasets with a known truth and adjustable difficulty and evaluates models against an oracle. It is a generator of tasks, not a single dataset.

**Problem.** Public policy-level insurance data are scarce and old, they are anonymised and released under different licences. On real data the true relationship is unknown, so one cannot say how far a model is from the best possible prediction.

**What we build.** A family of "worlds": each world is defined by a difficulty level, knobs and `dgp_seed`. For every policy the true frequency λ and (from v0.2) the true mean severity μ are known. Model evaluation is built in and is computed against this truth.

**Users:** researchers of pricing methods, teachers and students of actuarial programmes, practitioners testing pipelines, organisers of competitions.

**Non-goals:**

- Computing real tariffs. Synthetic data reflect the generator's assumptions, not real risk.
- Anonymisation of real data and general-purpose synthetic data generation (the niche of SDV, CTGAN).
- Training the core on row-level real data. A module that fits a world to a portfolio is possible only after 1.0 and only as an option.

**Difference from existing projects.** [insurance-datasets](https://pypi.org/project/insurance-datasets/) (MIT) provides one fixed British world with a simple Poisson-gamma DGP. [insurance-synthetic](https://pypi.org/project/insurance-synthetic/) fits copulas to someone else's portfolio. insbench provides a family of worlds, difficulty knobs, evaluation against an oracle and tables in the format of freMTPL2.

## Hard invariants

These rules apply at every stage. Any of them can be changed only with the human's explicit consent.

1. **Reproducibility.** Same insbench version + same parameters and seeds + numpy within the supported range = same data. Integer and categorical columns match bit for bit, floating-point columns with `rtol=1e-10`. Checked by golden tests at the ends of the numpy range; the numpy version is recorded in the world card (D-007).
2. **Named random streams.** Every component (features, heterogeneity, claims, corruption, split) gets its own stream: `SeedSequence(entropy=seed, spawn_key=(domain, crc32(name), crc32(sub), ...))`, where `domain` is 0 for world streams and 1 for sample streams, and `sub` are optional sub-names (for example, a separate stream for each feature). Seeds are integers in [0, 2¹²⁸): for larger values `SeedSequence` encodes the seed and the key ambiguously. The bit generator is `PCG64DXSM`, named explicitly. Python's built-in `hash()` is forbidden because it is randomised. Adding a new component does not change the output of the existing ones at the default knob values (D-008). For hidden suite tasks a sample stream may take its entropy from HMAC-SHA-256 of the seed and the stream key instead of the seed itself (D-160); the default path is unchanged, and world streams refuse a keyed seed.
3. **Two seeds.** `dgp_seed` selects the world (coefficients, functions, interaction pairs, reference sample). `seed` selects the sample from the world. Their streams do not overlap: the domain is part of the stream key, so this holds even when `dgp_seed == seed`.
4. **Known truth.** For every policy, `lambda_true` (the expected annual frequency given the features) and, from v0.2, `mu_true` (the expected severity of one claim) are stored. From v0.3, under concept drift or inflation, `lambda_true` is the expected annual frequency given the features and the policy's period (its average over the period) and `mu_true` the claim-weighted mean severity over the period; the start and claim dates are always generated and never enter `X` (D-086). The truth is stored separately from the features and never enters `X`.
5. **No real row-level data.** Calibration uses aggregates only: published ones or ones computed locally on open datasets. The real data themselves are not committed. The source of every number is given in `docs/calibration.md`.
6. **Licences.** Code: MIT (the default, see the open questions). Generated data: CC0, stated explicitly in the README and in the world card.
7. **Core dependencies:** only `numpy`, `scipy`, `pandas`. Everything else goes into extras (`baselines`, `polars`). Dependencies with non-commercial licences (for example SDV under the BSL) are forbidden.
8. **Versioning.** Before 1.0, any change of the data under the same seeds is recorded in the CHANGELOG. After 1.0, generation does not change within a major version.
9. **Honest tests.** If a level does not meet its criteria, the generator (DGP) or the level preset is fixed, not the test threshold.

## Data generating process (DGP)

A world = feature distributions + true frequency and severity functions. Data are sampled from the world; the truth is stored next to them in a separate table.

### Features and exposure (v0.1)

Features are sampled sequentially along a fixed DAG of conditional distributions, without copulas: this makes the world easier to reproduce and to describe in the card. The ranges below are initial and are refined during calibration.

| Feature | Type | Values | Depends on |
| --- | --- | --- | --- |
| `driver_age` | int | 18–90 | — |
| `licence_years` | int | 0 … driver\_age − 18 | driver\_age |
| `bonus_malus` | int | 50–230 | licence\_years, noise |
| `vehicle_age` | int | 0–30 | — |
| `vehicle_power` | ordinal | 4–15 | driver\_age (weakly) |
| `vehicle_brand` | category | 12 levels | vehicle\_power |
| `fuel` | category | diesel, petrol, hybrid | vehicle\_age |
| `region` | category | 20 levels | — |
| `density` | float | 1–30,000 people/km², lognormal | region |
| `area` | ordinal | A–F | derived from density |
| `exposure` | float | clean exposure ∈ (0, 1\] years, a whole number of days / 365; from v0.4 the recorded exposure of the observed data ∈ (0, 448/365\] (D-131) | independent of the features; from v0.3 each policy also has a start date, kept outside `X` (D-086); renewals and cancellations are deferred beyond v0.4, renewals to a post-1.0 experience-rating track (D-087, D-128) |

The share of full years is set by the knob `full_year_share`; the distribution of partial terms is fixed in `docs/spec.md`. Target values are kept in `docs/calibration.md`.

### True frequency

```latex
\begin{aligned}
\eta_i &= \sum_{k} \sqrt{w_k}\, z_k(x_i), \qquad w_\mathrm{lin} + w_\mathrm{nonlin} + w_\mathrm{inter} = 1 \\
\log \lambda_i &= \beta_0 + s \cdot \frac{\eta_i}{\operatorname{sd}_{\mathrm{ref}}(\eta)} \\
N_i \mid x_i, \Theta_i &\sim \operatorname{Poisson}(e_i \lambda_i \Theta_i), \qquad \Theta_i \sim \operatorname{Gamma}(1/\varphi,\ \varphi)
\end{aligned}
```

- `z_k` are the components `lin`, `nonlin`, `inter` and, from v0.3, `vehicle_model` and `postcode`. Each is centred and scaled to sd = 1 on the reference sample.
- `w_k` are the nominal weights of the components, set by the level. The three base weights (`weights`: lin, nonlin, inter) sum to 1. The weights of `vehicle_model` and `postcode` (`vehicle_model_weight`, `postcode_weight`, from v0.3) are nominal on the same scale and come on top, so the five weights sum to 1 + w_vm + w_pc (D-084). `lin` and `nonlin` are not orthogonalised. `inter` depends only on the features of its own terms and is residualised on the reference sample on the additive functions of those features, so no additive function of them in that design can represent it, and a feature in no interaction term moves log λ by exactly its main effect; it is not orthogonal to `lin` or `nonlin` (D-016 as revised by D-063). The shares of η (linear, non-linear additive, interaction, and from v0.3 vehicle model and postcode, D-097) are measured on the reference sample and stored in the card. `s` (`signal_strength`) is the overall spread of log λ.
- Reference sample: 200,000 policies from the same world, a separate stream `ref`. It is drawn with the default portfolio knobs (`dependence_strength` 1, `full_year_share` 0.25), so the world (the truth function) depends on neither `dependence_strength` nor `full_year_share`: other values change only the portfolio, and `target_freq` then holds on the reference sample, not exactly on the portfolio. From v0.3 the reference sample also has the columns `vehicle_model` and `postcode`, each only when its weight is positive (D-084, amending D-056). The normalisation does not depend on `n_policies`.
- β₀ is computed in closed form, so that the exposure-weighted mean λ on the reference sample equals `target_freq`: β₀ = log(target\_freq) − log(Σ_ref e·exp(s·η̃) / Σ_ref e), where η̃ = η / sd_ref(η) (D-021).
- Θ is the unobserved heterogeneity with mean 1 and variance φ (`frailty_var`). The oracle is λᵢ, not λᵢΘᵢ: Θ cannot be recovered from the features.
- λ is not rounded before the counts are sampled; `lambda_true` stores exactly the λ used for sampling. Rounding does not protect against platform differences in the last bits (near a rounding boundary they still give different results), and the golden tests check that the counts match bit for bit (D-015).

**Components:**

- **`lin`:** linear effects of the numeric features and one-hot effects of the categorical ones. The signs are plausible (bonus-malus and density raise the risk), the magnitudes are random per `dgp_seed`.
- **`nonlin`:** anchored shapes with random perturbations constrained to the anchor's shape: increasing for bonus-malus and density, decreasing and saturating for vehicle age, U-shaped for driver age. Implementation: B-splines with random coefficients around the anchor and random knots that do not coincide with the knots of `PoissonGAM`, plus monotone step functions of vehicle age and bonus-malus. Every summand is standardised and saturated (D-027). The share of steps is set by the knob `step_share`; level 1 has smooth shapes only (D-022). The main effect of every numeric feature (its `lin` and `nonlin` parts together) has a guaranteed direction: non-decreasing in bonus-malus, density and vehicle power, non-increasing in vehicle age and licence years, non-increasing and then non-decreasing in driver age. On level 1 the U-shape of driver age is exaggerated relative to real portfolios, so that non-linear shapes carry a measurable share of the attainable Score: plausible monotone shapes are otherwise mostly captured by a log-linear model on the right transforms.
- **`inter`:** products of normalised functions for pairs from a whitelist of plausible pairs, for example driver\_age × vehicle\_power, density × vehicle\_age, bonus\_malus × driver\_age. The sign of each term is random, except for a documented prior: in the pair driver\_age × vehicle\_power, power raises the risk more for young drivers (in the triple with density the direction flips with density, D-054). The number of pairs and the order (2 or 3) are set by the level.

### Severity (v0.2)

- Mean severity: log μᵢ = γ₀ + s\_sev·η̃ᵢ^sev. The severity signal is weaker than the frequency signal; `s_sev` is 0.3 by default.
- Claim amount = μᵢ · Y · Θᵢ^ρ / E\[Θ^ρ\]. Y is a mixture of a body (gamma with shape κ or lognormal with σ) and a Pareto tail (probability `tail_prob`, index `tail_alpha` > 1), normalised analytically to mean 1.
- ρ (`freq_sev_dependence`) links frequency and severity through the shared heterogeneity.
- Truth: `pp_true` = λᵢ μᵢ E\[Θ^(1+ρ)\] / E\[Θ^ρ\] is the expected pure premium per year; `mu_true` = pp\_true / λᵢ. For gamma Θ the moments are computed in closed form.

### Output format

- `policies`: policy\_id, features, exposure, claim\_count (as in freMTPL2freq); from v0.3 also start\_date, which is not a feature (D-086).
- `claims` (from v0.2): policy\_id, claim\_id, amount (as in freMTPL2sev); from v0.3 also claim\_date (D-086).
- `truth`: policy\_id, lambda\_true, mu\_true, pp\_true; a separate table that never enters the features.
- From v0.4, when a defect knob is positive, `policies` holds the observed records (with missing values, input errors, recorded exposure and zero-claim copies) and a new table `policies_clean` the clean policies in the same format; `claims` and the truth stay clean (D-126, D-130).

## Difficulty axes and levels

Difficulty is set by knobs. A level is a named preset of knobs with a defining structure and criteria on class ceilings (see "Class ceilings"). Any knob can be overridden through `overrides`; the final values are recorded in the world card.

### Knobs

| Knob | Axis | Default | Since |
| --- | --- | --- | --- |
| `target_freq` | scale | 0.10 per year | 0.1 |
| `signal_strength` | signal strength (sd of log λ) | 0.6 | 0.1 |
| `weights` (lin, nonlin, inter) | shape of the effects, interactions | per level | 0.1 |
| `n_interactions`, `interaction_order` | interactions | per level; order 2 | 0.1 |
| `step_share` | share of step functions in `nonlin` | per level | 0.1 |
| `full_year_share` | share of policies with a full year of exposure | 0.25 | 0.1 |
| `frailty_var` | heterogeneity | 0.3 | 0.1 |
| `n_noise_features` | redundant features | 0 | 0.1 |
| `dependence_strength` | for each coupled feature separately, the probability that a policy's value follows its actual parent in the DAG (otherwise the parent is an independent draw of its marginal); range [0, 1]; the marginals of the DAG features do not depend on it | 1.0 | 0.1 |
| `target_sev`, `sev_signal_strength`, `severity_family`, `tail_prob`, `tail_alpha`, `freq_sev_dependence` | severity | 2,000 (provisional, D-064), 0.3, gamma, 0, 2.5, 0 | 0.2 |
| `n_vehicle_models`, `vehicle_model_weight`, `n_postcodes`, `spatial_range`, `postcode_weight` | cardinality, geography; the two weights are nominal, on top of `weights` (D-084) | off (counts and weights 0; `spatial_range` 0.15) | 0.3 |
| `covariate_drift`, `concept_drift`, `inflation` | time | 0 | 0.3 |
| `missing_rate`, `missing_mechanism`, `error_rate`, `duplicate_rate`, `exposure_error_rate` | data quality (observation knobs: they change only the observed records): `missing_rate` per eligible cell, `missing_mechanism` MCAR, MAR or MNAR, `error_rate` per eligible cell, `duplicate_rate` and `exposure_error_rate` per policy; `exposure_error_rate` added by D-131 | 0, MCAR, 0, 0, 0 | 0.4 |

An unknown key in `overrides` raises `ValueError` that suggests the closest name. A knob from a future version raises `NotImplementedError`, even at its default value. The valid ranges of the knobs are in `docs/spec.md`.

### Levels

| Level | World | w: lin / nonlin / inter | Other | Defining structure | Since |
| --- | --- | --- | --- | --- | --- |
| 0 | GLM world | 1 / 0 / 0 | φ = 0.1, no noise features | log-linear: a Poisson GLM on the linear design is correctly specified | 0.1 |
| 1 | Smooth non-linearities | 0.4 / 0.6 / 0 | φ = 0.3 | monotone and U-shaped main effects that the linear design cannot follow; additive, no interactions | 0.1 |
| 2 | Interactions | 0.3 / 0.3 / 0.4 | φ = 0.3, 10 noise features | pairwise interactions that no additive model can represent; monotone step functions | 0.1 |
| 3 | Cardinality and geography | 0.3 / 0.3 / 0.4 | hundreds of vehicle models, postcodes with spatial correlation | high-cardinality hierarchy (brand → model) and spatially correlated risk | 0.3 |
| 4 | Real life | as level 3 | level 3's knobs; heavy severity tail (`tail_prob` 0.05, `tail_alpha` 2.5); drift (`covariate_drift` 0.5, `concept_drift` 0.25, `inflation` 0.03); data defects: `missing_rate` 0.10 with `missing_mechanism` MNAR, `error_rate` 0.045 (both tuned, D-140), `duplicate_rate` 0.01, `exposure_error_rate` (D-131) 0.0124; all provisional (D-132, D-139) | no single structure: the structures of levels 1–3 and of the time axis at once; robustness: every baseline fits and predicts on the observed data, the evaluation uses the clean truth, and the defects cost the models that read `X` (D-129) | 0.4 |

The weights and φ in the table are initial (the tuned level-1 weights are 0.1 / 0.9 / 0, D-053). In v0.1 the agent tunes the level weights and the signal strength so that the acceptance criteria hold and records the result in the decision log; the tuned presets are in `docs/spec.md`, §7 (level 3: §12.7; level 4: §13.10, where only `missing_rate` and `error_rate` are tuned, D-140).

## Evaluation against the oracle

A model is judged by how far its prediction λ̂ is from the true λ, not only by the noisy observed claims. `evaluate` takes a prediction of the annual frequency λ̂ᵢ > 0 for each test policy and accounts for exposure itself.

### Main metric: expected excess deviance

The Poisson deviance is a Bregman divergence. Therefore the expected loss of a prediction relative to the oracle equals the deviance computed with the true mean in place of the observation. This holds for any distribution of N with mean eλ, including the mixture with Θ, and the metric carries no noise from random claims.

```latex
\Delta_i = 2 e_i \left[ \lambda_i \log\frac{\lambda_i}{\hat\lambda_i} - \lambda_i + \hat\lambda_i \right],
\qquad
\mathrm{Excess} = \frac{\sum_i \Delta_i}{\sum_i e_i}
```

From v0.2 the same principle gives metrics for severity (gamma deviance with `mu_true`) and for the pure premium (Tweedie deviance with `pp_true`).

### Normalised score

```latex
\mathrm{Score} = 1 - \frac{\mathrm{Excess}(\text{model})}{\mathrm{Excess}(\text{null})}
```

null is the best constant on the truth over the evaluated part: c\* = Σeλ / Σe. It minimises Excess among all constants and needs no training part, which `evaluate` does not see (D-017). Score is 1 for the oracle and 0 for c\*, and it can be negative; the baseline model `Null`, fitted on train, gets a Score slightly below zero.

Score depends on the sample size, the frequency and the signal strength, so it is not comparable across levels or sample sizes. Between training draws at 200,000 policies the Score of a model varies with a standard deviation of about 0.01, so differences of about 0.02 on one seed are noise.

### Class ceilings

The ceiling of a model class on a dataset is the largest Score that any predictor in the class can reach there: the Score of the Kullback-Leibler projection of the true rate on the class.

```latex
\mathrm{Ceiling}(C) = 1 - \frac{\min_{f \in C} \mathrm{Excess}(f)}{\mathrm{Excess}(c^*)}
```

- **linear:** the linear design of the GLM (the `lin` design, D-025);
- **additive:** any function of each integer and categorical base feature of the truth (`vehicle_model` and `postcode` never enter a class, D-097) and a cubic spline with 20 interior knots of log density, summed over the features.

At interaction order 2 the truth is a sum of pairwise functions, so a pairwise ceiling is 1 by construction and is not computed. `Task.ceilings(on=dataset)` computes the ceilings on a dataset of the task. Levels are defined by their ceilings. Baseline rankings are results, reported with learning curves over n, not acceptance criteria.

### Additional metrics in `Report`

| Field | What it shows |
| --- | --- |
| `observed_deviance`, `oracle_observed_deviance` | mean deviance on the observed N for the model and for the oracle, which is what a practitioner sees |
| `gini_ratio` | Gini of the model / Gini of the oracle; concentration curve: cumulative exposure on the X axis, cumulative expected claims eᵢλᵢ on the Y axis, policies sorted by decreasing λ̂, equal λ̂ merged into one segment (D-019) |
| `calibration` | Σeλ̂ / Σeλ overall and by deciles of λ̂ (exposure-weighted), plus the largest absolute log ratio over the deciles |

Coefficient recovery is not part of `Report`: `evaluate` receives only the prediction. It is computed by a separate function in `insbench.baselines` for the GLM at level 0: estimated coefficients against the true ones from the card, robust standard errors and a joint Wald test (D-018).

### Baseline models (`insbench[baselines]`)

All baseline models implement `fit(Dataset) -> self` and `predict(Dataset) -> np.ndarray` returning the prediction of their target (λ̂, μ̂ or the pure premium), like user models.

- `Null`: a constant.
- `PoissonGLM`: statsmodels, offset log e, numeric features linear, categorical ones one-hot. From v0.3 it also one-hot encodes `vehicle_model` and `postcode` when they are columns of `X` (the flat GLM, fitted by a sparse Newton engine on numpy and scipy; D-089).
- `PoissonGAM`: the same GLM with B-splines of the numeric features (patsy `bs`), without a dependency on pygam.
- `LightGBMPoisson`: objective `poisson`, `init_score` = log e + log(ΣN/Σe) of the training data, fixed hyperparameters.
- `Oracle`: returns `lambda_true`. Serves as a check of the metrics: Excess = 0, Score = 1.
- `GammaGLM` (v0.2): gamma GLM with log link on the design of `PoissonGLM`, one row per claiming policy, robust covariance clustered by policy. Unchanged in v0.3: it keeps the v0.2 design and ignores `vehicle_model` and `postcode` (D-089).
- `LightGBMTweedie` (v0.2): objective `tweedie`, variance power 1.5, the fixed hyperparameters of `LightGBMPoisson`.
- `PoissonGLMM(spatial=True)` (v0.3): the fixed part of `PoissonGLM` plus random effects, iid for the vehicle models (shrinkage towards the brand) and a proper conditional autoregressive prior on the postcode grid (iid with `spatial=False`), with the penalties chosen by empirical Bayes; core dependencies only (D-089).
- From v0.2 `Null` and `Oracle` take `target=` (`"frequency"`, `"severity"`, `"pure_premium"`).
- From v0.4 every baseline handles missing values, invalid values and a recorded exposure above 1 internally, by rules that act only on a cell or row with a defect, so its results on data without defects are those of v0.3 bit for bit; a missing value no longer raises `ValueError`, an unknown label still does (D-127; the rules are in `docs/spec.md`, §13.9).

## Public API

The public API is minimal: `make_task`, `list_levels`, `Task`, `Dataset`, `Report`, `Card`, `Ceilings`, from v0.3 `postcode_table` (D-088), and from 1.0 the scorers without a task `evaluate`, `evaluate_severity` and `evaluate_pure_premium`, the type `Calibration` of `Report.calibration`, the exception `WorldError` and the warning `ReproducibilityWarning` (with `__version__`, the 15 entries of `insbench.__all__`), plus the 12 names of `insbench.baselines` (D-175). The package `insbench.suite` (suite definitions, `open_task`, `load_part`, `verify`, the submission files and their scoring) and the command `insbench suite` are provisional: they may change in a minor release. Every other module is internal, whether or not it can be imported, and may change without notice. Before 0.1 the signatures may be refined; after 0.1 changes of the public API are agreed with the human. The interface of 1.0 was agreed on 2026-12-17 (D-175); from 1.0 it follows semantic versioning with a data clause (`docs/stability.md`, D-176).

```python
def make_task(level: int = 0, *, n_policies: int = 100_000, dgp_seed: int = 0,
              seed: int = 0, overrides: dict | None = None) -> Task: ...

def list_levels() -> pd.DataFrame: ...   # levels, their knobs and defining structures

def postcode_table(n_postcodes: int) -> pd.DataFrame: ...  # from v0.3: postcode, region, x, y, col, row (D-088)

# from 1.0: scorers without a task; arrays by position, the caller aligns them by policy_id (D-175)
def evaluate(pred_rate: np.ndarray, /, *, lambda_true: np.ndarray, exposure: np.ndarray,
             claim_count: np.ndarray) -> Report: ...
def evaluate_severity(pred_severity: np.ndarray, /, *, mu_true: np.ndarray, lambda_true: np.ndarray,
                      exposure: np.ndarray, claim_count: np.ndarray, claim_policy: np.ndarray,
                      claim_amount: np.ndarray) -> Report: ...
def evaluate_pure_premium(pred_premium: np.ndarray, /, *, pp_true: np.ndarray, exposure: np.ndarray,
                          claim_count: np.ndarray, total_amount: np.ndarray,
                          power: float = 1.5) -> Report: ...

class Task:
    def split(self, kind: str = "random", test_size: float = 0.2) -> tuple[Dataset, Dataset]: ...
    # from 1.0 the prediction is positional-only in the three evaluate methods (D-175)
    def evaluate(self, pred_rate: np.ndarray, /, *, on: Dataset) -> Report: ...
    def evaluate_severity(self, pred_severity: np.ndarray, /, *, on: Dataset) -> Report: ...  # from v0.2
    def evaluate_pure_premium(self, pred_premium: np.ndarray, /, *, on: Dataset,
                              power: float = 1.5) -> Report: ...  # from v0.2
    def ceilings(self, *, on: Dataset) -> Ceilings: ...  # class ceilings on the dataset
    def truth(self, on: Dataset) -> pd.DataFrame: ...   # policy_id, lambda_true (+ mu_true, pp_true)
    def clean_data(self, on: Dataset) -> Dataset: ...   # from v0.4: the clean policies of `on` (D-126)
    def card(self) -> Card: ...                         # description of the world, serialised to JSON

@dataclass(frozen=True)
class Dataset:
    policy_id: np.ndarray
    X: pd.DataFrame                  # features only, without the truth
    exposure: np.ndarray
    claim_count: np.ndarray | None   # from 1.0: None in an unlabelled part (D-175)
    claims: pd.DataFrame | None      # from v0.2: policy_id, claim_id, amount (+ claim_date from v0.3)
    start_date: np.ndarray | None    # from v0.3: datetime64[D], outside X (D-086)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, *, claims: pd.DataFrame | None = None,
                   feature_dag: dict | None = None) -> Dataset: ...  # from 1.0: the inverse of to_frame()

@dataclass(frozen=True)
class Ceilings:
    linear: float                    # largest Score of the linear class
    additive: float                  # largest Score of the additive class
    best_constant_excess: float      # Excess(c*)
    linear_excess: float             # smallest Excess in the linear class
    additive_excess: float           # smallest Excess in the additive class
    n_policies: int

class WorldError(RuntimeError): ...             # from 1.0: make_task cannot build the world
class ReproducibilityWarning(UserWarning): ...  # from 1.0: make_task on a numpy release not verified (D-176)
```

**Usage example:**

```python
from insbench import make_task
from insbench.baselines import PoissonGLM

task = make_task(level=2, n_policies=200_000, dgp_seed=7, seed=42,
                 overrides={"n_noise_features": 20})
train, test = task.split()
model = PoissonGLM().fit(train)
print(task.evaluate(model.predict(test), on=test))
```

**API rules:**

- `split(kind=...)`: `"random"` from v0.1, `"out_of_time"` from v0.3. The random split is deterministic through the stream `split`; the out-of-time split uses no stream: the policies that start last form the test part (D-106).
- `evaluate` checks the length and the positivity of the prediction and gives a clear error on a mismatch.
- From 1.0 a dataset may be unlabelled: `claim_count` and `claims` are `None`, as in the test part of a hidden task loaded by `insbench.suite.load_part`. `predict` of every baseline, `truth` and `clean_data` work on it; every `fit`, `Task.evaluate`, `Task.evaluate_severity`, `Task.evaluate_pure_premium`, `Task.ceilings` and `coefficient_recovery` raise `ValueError`. `to_frame()` then omits `claim_count`; `Dataset.from_frame` is the inverse of `to_frame()` (D-175).
- The top-level `evaluate`, `evaluate_severity` and `evaluate_pure_premium` take the truth, the clean exposure and the claims as required keywords; on the test part of a task they give the `Report` of the `Task` method (D-175).
- From 1.0 `Null.rate` is removed (use `Null.constant`), and the constructor argument and attribute `params` of `LightGBMPoisson` and `LightGBMTweedie` are named `hyperparameters` (D-175).
- From v0.4, on a task with a defect knob positive, the task's data and the parts of `split` hold the observed records; the split is decided on policies, a training part holds every record of its policies (copies included) and a test part only the original record of each of its policies. `evaluate`, `evaluate_severity`, `evaluate_pure_premium`, `truth` and `ceilings` read the clean exposure, counts and truth by policy, and `clean_data(on)` returns the clean records of the policies of `on`. With every defect knob at 0 nothing changes (D-126).
- The truth is available through `truth()` on purpose: these are synthetic data for research. Hidden worlds keep the leaderboard honest.
- `Report` prints as a compact table and has `to_dict()`; `Ceilings` has a readable repr and `to_dict()`.
- `Card` contains the versions of insbench and numpy, the level, all knobs, both seeds, the feature DAG, the weights and coefficients of the components and their measured shares, the spline knots and coefficients, the interaction pairs and their signs, β₀, the calibration targets and the achieved statistics (mean frequency, share of policies with claims, Gini of the oracle). The card and the same version of the package rebuild the world completely. From v0.4 the card also describes the data defects (`corruption`, `None` without defects) and their realised statistics, card schema 4 (D-126). insbench 1.0 keeps card schema 4 and reads the cards of 0.4 (D-178, D-217).
- CLI from v0.2: `insbench generate --level 2 --dgp-seed 7 --seed 42 --out data/` writes `policies`, `claims` and `truth` to Parquet or CSV plus `card.json`; from v0.3 also `postcodes` (`postcode_table`) when `n_postcodes` > 0 (D-088); from v0.4 also `policies_clean` when a defect knob is positive (D-126).

## Architecture and standards

The pipeline is one-directional: parameters → world → portfolio → truth → claims → corruption → task → report. `dgp_seed` feeds only the world, `seed` everything else.

Pipeline steps: parameter validation → world from `dgp_seed` (coefficients, functions, reference sample, normalisation, β₀) → portfolio from `seed` (features, exposure) → truth λ → claims (Θ, N) → corruption (from v0.4: an observation layer, run only when a defect knob is positive, that derives the observed records from the clean features, day counts and start days and never reads the claims, Θ or the truth; D-126) → task (split) → report.

The truth (λ, μ) is computed from the world and the features (and, under concept drift or inflation, the policy's period, D-086) without randomness. The user's model receives only train and test without the truth, and `metrics.py` compares its λ̂ with the oracle. From v0.4 train and test hold the observed records, and the metrics use the clean exposure, counts and truth (D-126).

### Repository structure

```text
insbench/
  __init__.py       # make_task, list_levels, __version__
  rng.py            # named random streams
  config.py         # knobs, level presets, validation of overrides
  world.py          # sampling the world from dgp_seed, calibration of β₀
  portfolio.py      # features and exposure along the DAG
  components/       # lin.py, nonlin.py, inter.py, highcard.py and spatial.py (v0.3)
  geography.py      # postcode geometry, postcode_table, postcode sampler (v0.3, D-088)
  severity.py       # true severity μ (v0.2)
  claims.py         # counts, heterogeneity, claim amounts (v0.2)
  timeline.py       # dates, drift, inflation, out-of-time split (v0.3); renewals deferred (D-087, D-128)
  corruption.py     # data defects (v0.4)
  missingness.py    # missing values by source block, MCAR/MAR/MNAR (v0.4, D-136)
  task.py           # Task, Dataset, split
  metrics.py        # Excess, Score, Gini, calibration
  ceilings.py       # class ceilings (Task.ceilings)
  card.py           # Card and JSON serialisation
  cli.py            # insbench generate (v0.2)
  baselines/        # null, glm, gam, gamma, lgbm, oracle, recovery; glmm (v0.3, D-089)
tests/  benchmarks/  docs/  notebooks/
```

### Stack

- Python ≥ 3.11 (D-005). Core: numpy ≥ 2.1, < 3; scipy; pandas (D-006).
- Build: hatchling, `pyproject.toml`. Extras: `baselines` (statsmodels, patsy, lightgbm), `parquet` (pyarrow, Parquet output of the CLI, v0.2), `dev`; `polars` when code uses it.
- Tests: pytest + hypothesis. Linter and formatter: ruff. Types: mypy, strict for the public API.
- Documentation: mkdocs-material.
- CI: GitHub Actions, Python 3.11–3.14 × Linux, macOS, Windows. The golden tests also run on the minimum and the latest supported numpy version.

### Code standards

- Full numpy vectorisation, no Python loops over policies.
- No global state: random generators are passed explicitly from `rng.py`.
- Type annotations and numpydoc docstrings for everything public.
- Parameter validation in `config.py` before generation starts.
- Performance: 1 M policies (frequency only) are generated in less than 10 s on one laptop core and within 2 GB of memory.

## Roadmap and acceptance criteria

Stages are carried out strictly in order. The next one starts only after the human has accepted the previous one against its acceptance criteria. Guideline for one developer at 10 hours a week: 6–9 months to 1.0.

### v0.0 -- Foundation (2–3 weeks)

- [x] Check the name on PyPI and GitHub, propose alternatives to the human if it is taken.
- [x] Repository: `pyproject.toml`, LICENSE (MIT), DATA\_LICENSE (CC0), README, CHANGELOG, CONTRIBUTING, `docs/decisions.md`, `docs/calibration.md`.
- [x] CI: ruff, mypy, pytest on the matrix from the section "Stack".
- [x] `rng.py` with named streams and tests of their independence.
- [x] Golden-test scaffolding.
- [x] `docs/spec.md`: move the mathematics from this document and refine the numbers for v0.1.

**Acceptance:** CI is green; a test confirms that a new named stream does not change the output of the existing ones.

### v0.1 -- Frequency (6–8 weeks)

- [x] `portfolio.py`: 10 features along the DAG and exposure.
- [x] Components `lin`, `nonlin`, `inter` with normalisation on the reference sample.
- [x] `world.py`: sampling of the world, calibration of β₀, heterogeneity Θ.
- [x] `claims.py`: claim counts.
- [x] Levels 0–2 and `overrides` with validation.
- [x] `Task`, `Dataset`, `split("random")`, `evaluate`, `truth`, `card`.
- [x] `metrics.py` and the baseline models `Null`, `PoissonGLM`, `PoissonGAM`, `LightGBMPoisson`, `Oracle`.
- [x] README with a quickstart and the notebook "GLM, GAM and GBM on levels 0–2".
- [x] Class ceilings (`Task.ceilings`), learning curves and the design-review revision (monotone shapes, interaction signs, `dependence_strength`).
- [ ] Release 0.1.0 on PyPI, only after the human's confirmation.

**Acceptance:**

- The mean observed frequency on 1 M policies is within ±2% of `target_freq`.
- Level 0, in each of the 20 acceptance worlds: the linear ceiling is 1 (≥ 1 − 10⁻⁶), `PoissonGLM` has Score ≥ 0.95, and the coefficients are recovered (the robust joint Wald test gives p ≥ 0.001). The original wording "all coefficients within two SE" would fail with ~40 coefficients even for a perfect generator (it holds with probability ≈ 13 %), D-018.
- Level 1: additive ceiling ≥ 0.98 and additive minus linear ceiling ≥ 0.08 in each world.
- Level 2: interactions carry ≥ 0.08 of the attainable Score (1 − additive ceiling ≥ 0.08) in each world.
- At level 1 the margin 0.08 is about four times the estimation cost of the 83-parameter `PoissonGAM` at the protocol size (200,000 policies; ceilings and Scores on the test part). At level 2 the `PoissonGAM` has 173 columns and costs about 0.05 of the Score, so 0.08 is only about 1.6 times its cost; there the criterion states that interactions carry a visible share of the attainable Score, and the level-2 preset is far above it on the tuning worlds.
- The acceptance worlds are fixed in advance: `dgp_seed` 1000–1019 with `seed` = `dgp_seed`; the presets are tuned on `dgp_seed` 0–99 with `seed` 0 (D-023). The protocol is in `docs/spec.md`, §9.
- The performance requirements of the section "Code standards" are met.
- The human goes through the quickstart from scratch in less than 10 minutes.

### v0.2 -- Severity and pure premium (4–6 weeks)

- [x] The `claims` table, severity families, Pareto tail, dependence between frequency and severity.
- [x] Analytical `mu_true` and `pp_true`.
- [x] Excess and Score metrics for severity and the pure premium.
- [x] Baseline models: gamma GLM and Tweedie LightGBM.
- [x] CLI `insbench generate`.
- [x] Realism report: aggregates against the targets from `docs/calibration.md`.

**Acceptance:** the mean severity is within ±5% of the target at `tail_alpha` > 2; the gamma GLM at level 0 recovers the severity coefficients; with severity switched off, the frequency data equal those of v0.1.

### v0.3 -- Complex features and time (6–8 weeks)

- [x] Hierarchy "brand → model" with hundreds of levels: `n_vehicle_models` (24–2000) models nested in the 12 brands, with an effect within the brand weighted by `vehicle_model_weight` (D-084).
- [x] Postcodes on a grid with spatially correlated risk (Gaussian random field): `n_postcodes` (200–5000) nested in the regions, a Matérn field with range `spatial_range`, weighted by `postcode_weight` (D-084), and the public `postcode_table` (D-088).
- [x] Level 3 (`geography`): level 2's knobs plus 400 vehicle models, 2000 postcodes, `spatial_range` 0.15 and both new weights 0.15 (D-098).
- [x] `timeline.py`: start dates and claim dates, always generated and kept outside `X` (D-086), drift of features (covariate drift) and dependencies (concept drift, with the truth a period average), severity inflation. Renewals and cancellations are deferred to v0.4 or later (D-087).
- [x] `split("out_of_time")` (D-106).
- [x] Baselines: the flat `PoissonGLM` on vehicle models and postcodes, the new `PoissonGLMM(spatial=True)`, `GammaGLM` unchanged (D-089).

**Acceptance** (D-085, D-090; the protocol is in `docs/spec.md`, §12.12), at the protocol size (200,000 policies, `split("random", 0.2)`, Scores on the test part):

- L3.1: at level 3, `PoissonGLMM` beats the flat `PoissonGLM` in at least 18 of 20 worlds. This is the original criterion "a model that accounts for the hierarchy or uses smoothing beats a flat GLM".
- L3.2: at level 3, `PoissonGLMM` beats `PoissonGLM` fitted without the columns `vehicle_model` and `postcode` in at least 18 of 20 worlds, so the high-cardinality structure is real and learnable.
- The criteria L3.1 and L3.2 stay comparisons of baselines because the benefit of a hierarchy or smoothing is an estimation effect at finite n: a flat GLM can represent one effect per level. The comparisons are reported with learning curves.
- L3.3: in every world, the shares of `vehicle_model` and `postcode` in the variance of log λ on the reference sample sum to at least 0.08.
- The mean observed frequency on 1 M policies at level 3 is within ±2% of `target_freq`.
- With drift switched on, the Score of every baseline model is lower on the out-of-time split than on the random split.
- With the new knobs at their defaults, every data value of v0.2 is unchanged bit for bit; only the start dates and claim dates are added (D-086).
- The acceptance worlds of v0.3 are fresh: `dgp_seed` 2000–2019 with `seed` = `dgp_seed`. The presets and drift settings are tuned on `dgp_seed` 0–99 with `seed` 0, and the v0.1 and v0.2 criteria stay on 1000–1019 and must still hold (D-090).

### v0.4 -- Real life (4–6 weeks)

- [x] `corruption.py`: the observation layer after the claims (D-126), with missing values (MCAR, MAR and MNAR, in `missingness.py`), input errors, duplicates as zero-claim copies with offset ids (D-130) and exposure artefacts, set by the new knob `exposure_error_rate` (D-131).
- [x] The clean truth is stored separately from the corrupted data: `Task.data` and the split parts hold the observed records, the evaluation, `truth` and `ceilings` use the clean data, `Task.clean_data` returns the clean policies, and the card (schema 4) and the command line (`policies_clean`) describe the defects (D-126).
- [x] Level 4 (`real_life`): level 3's knobs plus a heavy severity tail, drift and data defects; only `missing_rate` and `error_rate` are tuned, on `dgp_seed` 0–99 (D-139, D-140): 0.10 and 0.045.
- [x] Baselines on data with defects: every baseline handles missing values, invalid values and a recorded exposure above 1 internally, with v0.3 results on data without defects (D-127).
- [ ] Renewals and cancellations, deferred from v0.3 (D-087) and again from v0.4 (D-128); renewals go to a post-1.0 experience-rating track. Only forms that keep the oracle exact; the recorded designs are in `docs/spec.md`, §11.

**Acceptance** (D-129; the protocol is in `docs/spec.md`, §13.12), at the protocol size (level 4, 200,000 policies, `split("random", 0.2)` and for L4.1, A3 and the drift structure of L4.3 also `split("out_of_time", 0.2)`, Scores on the test part), each task compared with its twin, the same task with the defect knobs at 0:

- A1: with corruption switched off, the data equal those of v0.3 under the same seeds, bit for bit.
- A2: defects change only the observed data: the truth, the claims, the clean data and the policies of every split part equal the twin's.
- A3: metrics are always computed on the clean truth: `Oracle` scores 1 on the observed parts, and the evaluation on a test part equals that on its clean data.
- L4.1: every baseline fits on the observed training part and predicts the observed test part, on both splits.
- L4.2: the defects bite: Score(observed) < Score(clean) in at least 18 of 20 worlds for `LightGBMPoisson`, `PoissonGLMM`, `PoissonGLM` and `PoissonGAM` without the columns `vehicle_model` and `postcode`, `GammaGLM` (severity) and `LightGBMTweedie` (pure premium); the flat `PoissonGLM` and `PoissonGAM` are reported only.
- L4.3: no single structure: every structure of levels 1–3 and of the time axis is present; and a frequency check on 1,000,000 policies, ΣN/Σe within ±2% of Σeλ/Σe.
- The acceptance worlds of v0.4 are fresh: `dgp_seed` 3000–3019 with `seed` = `dgp_seed`. The level-4 preset is tuned on `dgp_seed` 0–99 with `seed` 0 and confirmed by the 4-sd rule of D-107 (D-140), and the criteria of v0.1–v0.3 on 1000–1019 and 2000–2019 must still hold (D-129).

### v1.0 -- Frozen benchmark (4–6 weeks)

- [x] Task suite `suite-2027.1`: levels × worlds (for example 5 × 20), part of the worlds hidden. Delivered: six cells × 20 worlds (levels 0–4 on the random split, level 4 also out of time), 48 open and 72 hidden tasks of 200,000 policies (D-158); the definition, the open half with its manifest, the practice suites `suite-practice` and `suite-tiny`, and the provisional `insbench.suite` and `insbench suite` (D-161, D-164, D-175).
- [x] The hidden half of `suite-2027.1`, by the human: the master key, the hidden build from the release commit, the complete manifest and the publication of the suite release (D-164, D-186). Done on 2026-12-24 to 2026-12-26 (D-244).
- [x] Hidden worlds are unpublished `dgp_seed` values kept in CI secrets; only the features, the exposure and the start date of the test part are published (D-160, D-161). Hidden seeds must be random 128-bit numbers: the code is open, the training part with claims is published, and a small seed space could be searched by likelihood. The sample seed of a hidden world is secret too, so the claims of the test part cannot be regenerated. Plan of the stage: every hidden seed derives by HMAC-SHA-256 from one 256-bit master key, the secret of a GitHub Actions environment (D-159, D-186); the sample streams of hidden tasks are keyed (D-160); the published files, the manifest, and a truth that is never stored but regenerated and checked against the manifest before scoring (D-161, D-162).
- [x] Hidden seeds hide the world, not the generator family: before v1.0, widen the structural randomisation per world (interaction pairs from all feature pairs, shapes from a larger library, random subsets of active features) or run separate open and blind tracks. Outcome (2026-12-22, D-217): the widening was tried as a knob `world_structure` and not adopted (D-171 to D-174); blind and open tracks by declaration, with the mark `family-informative`, stay (D-170, D-173).
- [x] Leaderboard: predictions are submitted by pull request, scored in GitHub Actions, and shown in a table on GitHub Pages. Delivered: the submission format, the rules `2027.1-r1` with submissions under CC0-1.0, unattended scoring, the ledger and the site, rehearsed locally with the public practice key (D-166 to D-169, D-186).
- [ ] The public leaderboard of `suite-2027.1`, by the human: the key in its two environments and, after the release, the switch to this suite (D-167, D-186). The seven reference rows are scored on it, and the last command of runbook step 25 opens it (D-247); before, a practice round scored `suite-practice` (D-239).
- [x] Published results of the baseline models: seven reference rows on the 48 open tasks, with the class ceilings (D-170, D-182); their hidden cells are scored by the leaderboard.
- [x] Draft preprint with the methodology, in `docs/paper/` (D-180).
- [ ] The human publishes the preprint.
- [x] API stabilisation: the public interface at 1.0 and the reading of cards, still schema 4 (D-175, D-178, D-217), the stability contract with a data clause (`docs/stability.md`, D-176), levels 0–4 frozen for major 1 (D-177).
- [x] The switch to semantic versioning with the release 1.0.0: merged, tagged and uploaded to PyPI by the human (D-164, D-181). Done on 2026-12-26 (D-244).

**Acceptance:** an external participant submits a result without help from a maintainer; generation of the whole suite is reproduced in CI. On 2026-12-26 the second clause is met (release record of 1.0.0) and the first is not: no outside person has submitted (D-242).

## Testing and self-checks

Tests check three things: that the code is correct, that the data are reproducible, and that the generator keeps its promises. Coverage of the core is at least 90%.

| Layer | What is checked | When it runs |
| --- | --- | --- |
| Unit tests | components have mean 0 and sd 1 on the reference sample; `inter` depends only on the features of its terms and is orthogonal to their additive functions; main effects have their guaranteed directions, and so does λ itself in every feature outside the interaction terms; β₀ gives `target_freq`; Excess(oracle) = 0, Excess ≥ 0, Score(c\*) = 0; ceilings: the linear ceiling is 1 at level 0, additive ≥ linear | every PR |
| Property tests (hypothesis) | for any valid `overrides`: clean exposure ∈ (0, 1\] and, from v0.4, recorded exposure ∈ (0, 448/365\] (D-131), counts ≥ 0, λ > 0, no NaN with corruption switched off | every PR |
| Golden tests | hashes of integer and categorical columns, floating-point columns with `rtol=1e-10`; 3 worlds × 3 levels × 5,000 policies | every PR, the whole OS and numpy matrix; macOS with the middle numpy releases after the merge (D-246) |
| Frozen manifest (from v1.0) | per golden cell, the column digests of the data and the truth and the card without its version fields equal those of v0.4 (`tests/golden/frozen_major_1.json`, `tests/test_frozen.py`), so the default path stays frozen for major 1 (D-177) | every PR, the whole OS and numpy matrix; macOS with the middle numpy releases after the merge (D-246) |
| Monte Carlo check of the metric | the mean difference between the observed deviances of a model and of the oracle over 1,000 simulations of N converges to the analytical Excess | every PR, small sample |
| Statistical (`@pytest.mark.slow`) | mean frequency, coefficient recovery at level 0, class ceilings per level; from v0.2 mean severity and severity coefficient recovery at level 0 | weekly CI and before a release |
| Performance | time and memory for 1 M policies | before a release, `benchmarks/` |
| Suite (from v1.0, `tests/suite/`) | test vectors of the derivation of hidden seeds and of the keyed streams; the suite files built, verified and read back, an open task equal to `make_task`, a task rebuilt from another world refused; submission files, error codes and scoring (D-159 to D-162, D-166, D-167) | every PR (`suite-tiny`); the slow suite (`suite-practice`); the open tasks of a published suite by the workflow "Suite (open)" (spec §14.9) |
| Leaderboard (from v1.0, `tests/leaderboard/`, `tests/test_workflows.py`) | every event of the scoring pipeline with `LocalForge` and the public practice key; quotas, the MAC of the ledger, hostile pull requests and comment texts, the escaped site; the workflows: actions pinned by SHA, the key in one step of one job (D-168, D-169, D-183) | every PR; the full rehearsal `python -m leaderboard.rehearsal` before a release |

Statistical tests use fixed seeds, so they are deterministic and do not flake. Thresholds come from the acceptance criteria and are not relaxed after the fact: if a test fails, the generator or the level preset is fixed.

## Agent working rules

The agent works in short iterations: one roadmap task, one branch and one PR with green CI.

### Work cycle

1. Before a stage, reread its section, the decision log and the open questions. Draw up a task plan and show it to the human.
2. For each task: branch, code, tests, docstrings, CHANGELOG entry, PR.
3. When something is unclear, first check `docs/decisions.md`, then ask the human. Do not block: tasks that do not depend on the answer can proceed in parallel.
4. At the end of a stage, run the acceptance checks and write a report.

### Always ask the human

- Changing a hard invariant, or the public API after 0.1.
- Choosing or changing a licence, the final name.
- Publishing on PyPI, creating releases, public messages, contacting authors of other projects.
- A new core dependency.
- Calibration numbers for which no source has been found.

### Decide independently (with a log entry)

- The internal structure of modules and the names of internal functions.
- Concrete knob values in the level presets, within the acceptance criteria.
- Hyperparameters of the baseline models.

Format of an entry in `docs/decisions.md`: date · decision · alternatives considered · rationale.

### Definition of done

The code is covered by tests, everything public is documented, the CHANGELOG is updated, CI is green. The public API has an example in the documentation.

### Forbidden

- Relaxing test thresholds to fit the result obtained.
- Committing real data, including freMTPL2, to the repository or the tests.
- Sacrificing reproducibility for speed.
- Publishing anything on behalf of the project without confirmation.

### Stage report

What was done; what deviates from the specification and why; a table of the Scores of the baseline models and the class ceilings by level, with learning curves; results of the acceptance checks; open questions to the human.

## Risks, open questions, glossary

### Risks

| Risk | Mitigation |
| --- | --- |
| numpy does not guarantee that the streams of `Generator` methods stay the same between versions (NEP 19) | golden tests on a matrix of numpy versions, a bounded numpy range in the dependencies, the numpy version in the card |
| The criticism "this is toy data" | calibration on aggregates and review by practising actuaries before 1.0 (no such review took place; spec §14.12.8) |
| Methods are fitted to the generator family | hidden worlds, new versions of the suite, separate open and blind tracks, the mark `family-informative`; a wider structural randomisation per world was tried and not adopted (2026-12-22, D-217) |
| Levels do not meet their ceiling criteria | change the shapes or the presets, not the tests |
| The project depends on one person | a small core, co-maintainers from v0.2 |
| Synthetic data are used for real tariffs | a disclaimer in the README and in the world card |

### Open questions to the human

- [x] Final name. Answered on 2026-12-22: `insbench` (D-239). The name was free on PyPI, and on GitHub there is only the unrelated, inactive `chasercodeio/INSBench`, checked on 2026-10-08.
- [x] Code licence: MIT (D-002).
- [x] Language of the code, docstrings, README and documentation: English (D-003). This overview is in English too, by the owner's instruction of 2026-12-12.
- [x] Calibration targets (mean frequency, share of policies with claims, feature distributions) and their sources. Frozen by the owner's decision of 2026-12-17: every constant without a source has the status "frozen, no source" in `docs/calibration.md` (D-177).
- [ ] Whether to contact the author of insurance-datasets before the start.
- [x] Where to keep the hidden seeds and host the leaderboard. Answered on 2026-12-17: in this repository; the hidden seeds derive from one master key, an environment secret of GitHub Actions plus one offline copy held by the owner; scoring unattended in Actions, the ledger on the branch `leaderboard-data`, the site on GitHub Pages (D-186).
- [x] v0.2: keep the acceptance criterion "Severity coefficients" at 200,000 policies, where it fails in acceptance world 1015 and has a measured size of 0.33 % per world, or run it on 1,000,000 policies, where the measured size is nominal (D-071, spec §11). Answered on 2026-12-17: 1,000,000 policies, in the worlds 1000–1019 and in fresh worlds `dgp_seed` 5000–5019 (D-179).
- [x] v0.2: sources for the mean severity (`target_sev` 2,000 is provisional) and the claim-size distribution (calibration.md). Frozen by the owner's decision of 2026-12-17 (D-177).
- [x] v0.3: the postcode is drawn by a Gaussian copula construction on the latent density (D-095). Confirm the reading that it is a fixed conditional distribution in the DAG, so that the sentence "without copulas" in "Features and exposure" stands, or amend that sentence (spec §11). The reading is confirmed by the owner's freeze decision of 2026-12-17 (D-177).
- [x] v0.3: confirm the noise estimate of the drift tuning rule on `dgp_seed` 0 with `seed` 1–20, which are neither acceptance worlds nor acceptance seeds, as a reading of D-090 (D-107, spec §11). Confirmed by the owner's freeze decision of 2026-12-17 (D-177).
- [x] v0.3: sources for the provisional constants of D-091 (calibration.md), and the other owner choices listed in spec §11 (entries marked v0.3). Frozen by the owner's decision of 2026-12-17 (D-177; the status of each entry is in spec §14.12).
- [x] v0.4: sources for the provisional constants of D-132 (calibration.md), and the other owner choices listed in spec §11 (entries marked v0.4). Frozen by the owner's decision of 2026-12-17 (D-177; the status of each entry is in spec §14.12).

### Glossary

| Term | Meaning |
| --- | --- |
| World | a specific true relationship selected by `dgp_seed` for the given level and knobs |
| DGP | data generating process |
| Knob | a difficulty parameter |
| Level | a named preset of knobs with a defining structure and criteria on class ceilings |
| Class ceiling | the largest Score that any predictor of a model class (linear, additive) can reach on a dataset |
| Oracle | the prediction equal to `lambda_true` |
| Exposure | the term of a policy in years: the clean exposure in (0, 1\]; from v0.4 the recorded exposure of the observed data in (0, 448/365\] (D-131) |
| Defect knob | one of the rates `missing_rate`, `error_rate`, `duplicate_rate`, `exposure_error_rate` (v0.4); with all four at 0 the data are those of v0.3 |
| Observed and clean data | from v0.4 the observed data are what a model sees (`Task.data` and the split parts, with the defects); the clean data are the policies as generated, without defects (`Task.clean_data`); the truth and the claims belong to the clean data, and the evaluation uses them (D-126) |
| Record | a row of the observed data: the original record of a policy or its copy (D-126, D-130) |
| Copy | a duplicate record of a policy: its observed original record with `claim_count` 0, no claims and the id 10⁹ + `policy_id`, placed right after its original in `Task.data` and in the training parts, never in a test part (D-130) |
| Heterogeneity Θ | an unobserved risk multiplier with mean 1 |
| Excess | expected excess deviance relative to the oracle |
| Score | 1 − Excess(model) / Excess(constant) |
| World card | JSON with a full description of the world |

### Sources

- [insurance-datasets on PyPI](https://pypi.org/project/insurance-datasets/): synthetic British data with a known DGP, MIT.
- [insurance-synthetic on PyPI](https://pypi.org/project/insurance-synthetic/): synthetic data on vine copulas, fitted to a portfolio.
- [SDV on PyPI](https://pypi.org/project/sdv/): Business Source License.
- [freMTPL2freq on OpenML](https://api.openml.org/d/41214) and [CASdatasets on GitHub](https://github.com/dutangc/CASdatasets): the table format that insbench follows.
