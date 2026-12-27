::: {#tbl-levels}
Table: The knobs that differ between the levels, from `insbench.list_levels()`.

| Knob | Meaning | 0 `glm` | 1 `smooth` | 2 `interactions` | 3 `geography` | 4 `real_life` |
| -------------------- | ---------------------------------- | ---------- | -------------- | ---------------- | ---------------- | ---------------- |
| `weights` | weights of the components `lin` / `nonlin` / `inter` | 1 / 0 / 0 | 0.1 / 0.9 / 0 | 0.3 / 0.3 / 0.4 | 0.3 / 0.3 / 0.4 | 0.3 / 0.3 / 0.4 |
| `n_interactions` | interaction terms | 0 | 0 | 3 | 3 | 3 |
| `step_share` | share of step functions in the non-linear component | 0 | 0 | 0.3 | 0.3 | 0.3 |
| `frailty_var` | variance of the frailty | 0.1 | 0.3 | 0.3 | 0.3 | 0.3 |
| `n_noise_features` | features without an effect | 0 | 0 | 10 | 10 | 10 |
| `tail_prob` | probability that a claim amount has a Pareto tail | 0 | 0 | 0 | 0 | 0.05 |
| `n_vehicle_models` | vehicle models, nested in 12 brands | 0 | 0 | 0 | 400 | 400 |
| `vehicle_model_weight` | weight of the vehicle-model effect | 0 | 0 | 0 | 0.15 | 0.15 |
| `n_postcodes` | postcodes, nested in regions | 0 | 0 | 0 | 2000 | 2000 |
| `postcode_weight` | weight of the postcode effect | 0 | 0 | 0 | 0.15 | 0.15 |
| `covariate_drift` | strength of the drift of the features, 0 to 1 | 0 | 0 | 0 | 0 | 0.5 |
| `concept_drift` | strength of the drift of the true frequency, 0 to 1 | 0 | 0 | 0 | 0 | 0.25 |
| `inflation` | claims inflation per year | 0 | 0 | 0 | 0 | 0.03 |
| `missing_rate` | probability that an eligible cell is missing | 0 | 0 | 0 | 0 | 0.1 |
| `missing_mechanism` | how missingness arises (no effect at rate 0) | `MCAR` | `MCAR` | `MCAR` | `MCAR` | `MNAR` |
| `error_rate` | probability of an input error in an eligible cell | 0 | 0 | 0 | 0 | 0.045 |
| `duplicate_rate` | probability that a policy has a duplicate record | 0 | 0 | 0 | 0 | 0.01 |
| `exposure_error_rate` | probability that a recorded exposure is an artefact | 0 | 0 | 0 | 0 | 0.0124 |
:::

The other knobs have one value at every level: `target_freq` 0.1, `signal_strength` 0.6, `interaction_order` 2, `dependence_strength` 1, `full_year_share` 0.25, `target_sev` 2000, `sev_signal_strength` 0.3, `severity_family` `gamma`, `tail_alpha` 2.5, `freq_sev_dependence` 0, `spatial_range` 0.15.
