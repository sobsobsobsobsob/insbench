# Calibration targets

**No number in this file has a source yet.** Every target below is a
provisional working value of the generator (see [spec.md](spec.md)), chosen
to be plausible for a motor portfolio but not taken from published statistics
or from real data. Read them as assumptions of the generator, not as facts
about any real portfolio. Replacing a provisional value with a sourced one,
or choosing a target where none exists, needs the owner's decision.

Every number the generator is calibrated to is listed here with its source
(invariant 5). Calibration uses **aggregates only**: published figures, or
figures computed locally from open datasets. Row-level real data is never
committed to the repository or used in tests, and the scripts that compute
aggregates download data to a cache outside the repository.

Status values: **needs source** (no target chosen yet; choosing one without a
source requires the owner's decision), **provisional** (a working value from
`spec.md`, not yet sourced), **sourced** (target and source recorded).

## Portfolio-level targets

| Quantity | Target | Status | Source | How computed |
| --- | --- | --- | --- | --- |
| Claim frequency (ΣN / Σe) | 0.10 per year (knob `target_freq`, all levels) | provisional | — | — |
| Share of policies with ≥ 1 claim | none (generated portfolios: 5.0–5.3 %, see below) | needs source | — | — |
| Mean exposure | 0.5570 years (exact, at `full_year_share` 0.25; spec §4.5) | provisional | — | — |
| Share of full-year policies | 0.25 (knob `full_year_share`) | provisional | — | — |
| sd of log λ | 0.6 at every level (knob `signal_strength`) | provisional | — | — |
| Frailty variance | 0.1 at level 0, 0.3 at levels 1 and 2 (knob `frailty_var`) | provisional | — | — |

`signal_strength` is 0.6 at every level; the value 0.45 that D-028 gave
level 1 is reverted (D-053). The weights of the level presets are set so
that the ceiling criteria of spec §9 hold on the tuning worlds (D-053,
D-057). They are properties of the benchmark, not statements about real
portfolios.

## Feature distributions

The current values are exact population values of the generator. They are
the same at every `dependence_strength` (spec §4, D-055): for each of the
five coupled features of the DAG separately, the knob is the probability
that a policy's value follows its actual parent; otherwise the parent is an
independent draw of the parent's marginal. It changes the dependence
between coupled features (for one edge, the covariance is proportional to
it; along the chain driver age → power → brand, to its square), not the
marginals of these ten features. corr(age, licence) comes from a logical
constraint, not a coupling, and is the same at every value. The odd noise
features have correlation 0.5 `dependence_strength` with their base
feature, so their marginal shape does depend on it.

| Feature | Target statistics | Current generator value | Status | Source | How computed |
| --- | --- | --- | --- | --- | --- |
| `driver_age` | mean, sd, share < 25, share > 70 | mean 45.58, sd 14.27 | needs source | — | — |
| `licence_years` | relation to age | mean 25.11, corr(age, licence) 0.980 | needs source | — | — |
| `bonus_malus` | share at minimum (50), quantiles | 63.85 % at 50, 90th percentile 76, mean 57.40 | needs source | — | — |
| `vehicle_age` | mean, share 0, quantiles | mean 6.68, sd 5.593 | needs source | — | — |
| `vehicle_power` | distribution over 4–15 | mean 6.47, sd 1.463 | needs source | — | — |
| `vehicle_brand` | level shares | spec §4.2 | needs source | — | — |
| `fuel` | diesel / petrol / hybrid shares | 49.88 / 45.45 / 4.67 % | needs source | — | — |
| `region` | level shares | $\Pr(r) \propto r^{-0.8}$ | needs source | — | — |
| `density` | median, 5 % and 95 % quantiles | 261.7; 16.2 and 4 603 | needs source | — | — |
| `area` | level shares | A–F 18.49 / 26.18 / 17.98 / 23.73 / 12.23 / 1.39 % | needs source | — | — |

## Achieved statistics of generated portfolios

What the card of a task reports (`card.calibration["achieved"]`, spec §6.1)
for the three level presets, at `dgp_seed` 0, `seed` 0 and 200,000 policies.
The targets hold exactly on the reference sample of the world; a portfolio
deviates from them by sampling noise.

| Statistic | Level 0 | Level 1 | Level 2 |
| --- | --- | --- | --- |
| Target frequency / sd of log λ | 0.10 / 0.6 | 0.10 / 0.6 | 0.10 / 0.6 |
| Claims | 11,214 | 10,917 | 10,955 |
| Total exposure (years) | 111,414.3 | 111,414.3 | 111,414.3 |
| Observed frequency ΣN / Σe | 0.1007 | 0.0980 | 0.0983 |
| Expected frequency Σeλ / Σe | 0.1001 | 0.1000 | 0.0998 |
| Share of policies with ≥ 1 claim | 5.25 % | 4.99 % | 5.10 % |
| sd of log λ | 0.5998 | 0.5999 | 0.5991 |
| Gini of the oracle | 0.352 | 0.381 | 0.348 |
| Mean exposure (years) | 0.5571 | 0.5571 | 0.5571 |
| Share of full-year policies | 25.10 % | 25.10 % | 25.10 % |

The features and exposure depend on `seed` and the knobs that shape the
portfolio, not on the level's other knobs, so the exposure rows are equal
across the three levels.

## Main effects and shares of the truth

Measured on the reference sample of the world (200,000 policies) at the
level presets, over `dgp_seed` 0–19, median [min, max]. The main effect of a
numeric feature is its `lin` and `nonlin` parts in log λ, other features
fixed, interactions excluded (`card.world["reference"]["main_effects"]`);
for a feature in none of the world's interaction terms it is the whole
effect of the feature (D-063).
The log range runs between the 1 % and 99 % quantiles of the feature on the
reference sample; the relativity is the exponential of its median, the
highest over the lowest frequency. None of these is a calibration target
yet (status: needs source).

| Feature | Level 1 log range | Level 1 relativity | Level 2 log range | Level 2 relativity |
| --- | --- | --- | --- | --- |
| `driver_age` | 1.608 [1.327, 2.012] | 5.0 | 0.762 [0.615, 0.984] | 2.1 |
| `licence_years` | 0.219 [0.138, 0.312] | 1.24 | 0.371 [0.237, 0.532] | 1.45 |
| `bonus_malus` | 0.701 [0.494, 1.002] | 2.0 | 0.787 [0.599, 0.952] | 2.2 |
| `vehicle_age` | 0.898 [0.601, 1.276] | 2.45 | 0.918 [0.690, 1.060] | 2.5 |
| `vehicle_power` | 0.258 [0.087, 0.410] | 1.29 | 0.440 [0.150, 0.701] | 1.55 |
| `density` | 0.770 [0.395, 1.435] | 2.2 | 0.632 [0.359, 1.022] | 1.9 |

The age curve has its minimum at age 46.5 [38, 49] at level 1 and 50
[41, 65] at level 2. The shares of the variance of log λ on the reference
sample (`card.world["reference"]["shares"]`: linear = R² on the linear
design, non-linear = what the additive class design adds to it,
interaction = the rest; D-051, D-063) are:

| Level (nominal weights) | Linear | Non-linear | Interaction |
| --- | --- | --- | --- |
| 1 (0.1, 0.9, 0) | 0.789 [0.697, 0.843] | 0.211 [0.157, 0.303] | 0 |
| 2 (0.3, 0.3, 0.4) | 0.652 [0.628, 0.681] | 0.054 [0.041, 0.089] | 0.288 [0.271, 0.309] |

The nominal weights overstate the non-linear share: monotone shapes are
largely linear in the transforms, so most of `nonlin` is captured by the
linear design.

**The level-1 U of driver age is exaggerated on purpose** (D-053). Against
the minimum of the age curve, drivers aged 20 have about 4.9 times the
frequency and drivers aged 90 about 4.8 times (medians over `dgp_seed`
0–99; 2.9–9.2 at age 90). The young-driver side is plausible: portfolios like
freMTPL2 show roughly 3–5 times. The old-age side is not calibrated: real
portfolios show roughly 1.5–2 times for the oldest drivers. Both comparisons
are rough figures without a recorded source. The exaggeration makes the
non-linearity of level 1 measurable at 200,000 policies with monotone
shapes; it is a modelling choice, not a calibration claim. Level 2 has the
same shape at its smaller `nonlin` weight: about 2.1 times at age 20 and
1.45 times (1.25–1.81) at age 90 (`dgp_seed` 0–19).

## Candidate sources (not yet used)

- freMTPL2freq ([OpenML 41214](https://api.openml.org/d/41214),
  [CASdatasets](https://github.com/dutangc/CASdatasets)): aggregates computed
  locally, e.g. the claim frequency, exposure distribution and marginal feature
  distributions. The dataset itself must not be committed (overview,
  "Forbidden"). Its license terms for derived aggregates should be confirmed
  first.
- Published portfolio statistics from insurers' associations or regulators,
  cited with URL and access date.
