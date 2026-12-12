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
| Share of policies with ≥ 1 claim | none (generated portfolios: 5.1–5.3 %, see below) | needs source | — | — |
| Mean exposure | 0.5570 years (exact, at `full_year_share` 0.25; spec §4.5) | provisional | — | — |
| Share of full-year policies | 0.25 (knob `full_year_share`) | provisional | — | — |
| sd of log λ | 0.6 at levels 0 and 2, 0.45 at level 1 (knob `signal_strength`; D-028) | provisional | — | — |
| Frailty variance | 0.1 at level 0, 0.3 at levels 1 and 2 (knob `frailty_var`) | provisional | — | — |

The level-1 value of `signal_strength` was set so that the acceptance
criteria of spec §9 hold on the tuning worlds (D-028). It is a property of
the benchmark, not a statement about real portfolios.

## Feature distributions

The current values are exact population values of the generator at
`dependence_strength` 1 (spec §4).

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
| Target frequency / sd of log λ | 0.10 / 0.6 | 0.10 / 0.45 | 0.10 / 0.6 |
| Claims | 11,214 | 10,947 | 11,091 |
| Total exposure (years) | 111,414.3 | 111,414.3 | 111,414.3 |
| Observed frequency ΣN / Σe | 0.1007 | 0.0983 | 0.0995 |
| Expected frequency Σeλ / Σe | 0.1001 | 0.0999 | 0.0997 |
| Share of policies with ≥ 1 claim | 5.25 % | 5.13 % | 5.15 % |
| sd of log λ | 0.5998 | 0.4499 | 0.5985 |
| Gini of the oracle | 0.352 | 0.260 | 0.340 |
| Mean exposure (years) | 0.5571 | 0.5571 | 0.5571 |
| Share of full-year policies | 25.10 % | 25.10 % | 25.10 % |

The features and exposure depend on `seed` and the knobs that shape the
portfolio, not on the level's other knobs, so the exposure rows are equal
across the three levels.

## Candidate sources (not yet used)

- freMTPL2freq ([OpenML 41214](https://api.openml.org/d/41214),
  [CASdatasets](https://github.com/dutangc/CASdatasets)): aggregates computed
  locally, e.g. the claim frequency, exposure distribution and marginal feature
  distributions. The dataset itself must not be committed (overview,
  "Prohibited"). Its license terms for derived aggregates should be confirmed
  first.
- Published portfolio statistics from insurers' associations or regulators,
  cited with URL and access date.
