# Calibration targets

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
| Claim frequency (ΣN / Σe) | 0.10 per year (knob `target_freq`) | provisional | — | — |
| Share of policies with ≥ 1 claim | — | needs source | — | — |
| Mean exposure | ≈ 0.56 years (spec §4.5) | provisional | — | — |
| Share of full-year policies | 0.25 (knob `full_year_share`) | provisional | — | — |
| sd of log λ | 0.6 (knob `signal_strength`) | provisional | — | — |
| Frailty variance | 0.1–0.3 by level | provisional | — | — |

## Feature distributions

| Feature | Target statistics | Status | Source | How computed |
| --- | --- | --- | --- | --- |
| `driver_age` | mean, sd, share < 25, share > 70 | needs source | — | — |
| `licence_years` | relation to age | needs source | — | — |
| `bonus_malus` | share at minimum (50), quantiles | needs source | — | — |
| `vehicle_age` | mean, share 0, quantiles | needs source | — | — |
| `vehicle_power` | distribution over 4–15 | needs source | — | — |
| `vehicle_brand` | level shares | needs source | — | — |
| `fuel` | diesel / petrol / hybrid shares | needs source | — | — |
| `region` | level shares | needs source | — | — |
| `density` | median, 5 % and 95 % quantiles | needs source | — | — |
| `area` | level shares | needs source | — | — |

## Candidate sources (not yet used)

- freMTPL2freq ([OpenML 41214](https://api.openml.org/d/41214),
  [CASdatasets](https://github.com/dutangc/CASdatasets)): aggregates computed
  locally, e.g. the claim frequency, exposure distribution and marginal feature
  distributions. The dataset itself must not be committed (overview,
  "Prohibited"). Its license terms for derived aggregates should be confirmed
  first.
- Published portfolio statistics from insurers' associations or regulators,
  cited with URL and access date.
