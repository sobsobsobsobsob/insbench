::: {#tbl-card}
Table: The keys of `card.json` in their order (schema 4, from `insbench.Card`). Names in the second column are keys inside the part.

| Key | What it holds |
| -------------------------------- | ------------------------------------------------------------------------------ |
| `schema_version` | the version of this layout, 4 |
| `insbench_version`, `numpy_version` | the versions that generated the task |
| `level` | the level whose knobs were the starting point |
| `n_policies` | the number of policies |
| `dgp_seed`, `seed` | the seed of the world and the seed of the sample |
| `knobs` | the values of all 29 knobs, changes against the level included |
| `feature_dag` | how the clean records are drawn: the rating features, vehicle models, postcodes and start dates in `features`, then `noise_features` and `exposure` |
| `world` | the truth: every constant of the frequency, among them the `components` with their weights, coefficients and curves, the intercept `beta_0` and the `linear_coefficients`; the same for the amounts in `severity`; the calendar with drift and inflation in `timeline`; and statistics on the reference sample in `reference`, among them the `shares` of the variance: `linear`, `nonlinear`, `vehicle_model`, `postcode` and `interaction` |
| `corruption` | how the data defects are made, one block each for `errors`, `exposure`, `missing` and `duplicates`; empty (null) when every defect is switched off |
| `calibration` | `targets`, what the knobs aim at, and `achieved`, what the portfolio has: for example `expected_frequency`, `observed_frequency`, `oracle_gini`, the figures `by_start_year` and the defects that occurred in `observed` |
| `data_license` | `CC0-1.0` |
| `disclaimer` | the data are synthetic and must not be used to set real premiums |
:::
