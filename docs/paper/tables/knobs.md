::: {#tbl-knobs}
Table: The 29 knobs of a world, from the package: the value of level 0, which `make_task` uses when no level is given, the values that a knob accepts and what it sets.

| Knob | Default | Accepted values | What it sets |
| ----------------------- | ----------- | ------------------------ | ---------------------------------------------------- |
| `target_freq` | 0.1 | above 0, at most 2 | Exposure-weighted mean of the true annual frequency on the reference sample |
| `signal_strength` | 0.6 | above 0, at most 3 | Standard deviation of `log(lambda)` on the reference sample |
| `weights` | 1 / 0 / 0 | three numbers of at least 0 with the sum 1 | Nominal weights `w` of the components `(lin, nonlin, inter)`, each standardised on the reference sample and summed as `sum_k sqrt(w_k) z_k` |
| `n_interactions` | 0 | 0 to 8 pairs or 0 to 4 triples | Number of interaction terms |
| `interaction_order` | 2 | 2 or 3 | Size of an interaction term: 2 (pairs) or 3 (triples) |
| `step_share` | 0 | 0 to 1 | Nominal weight of the step functions within `nonlin` |
| `frailty_var` | 0.1 | 0 to 10 | Variance of the unobserved heterogeneity; 0 switches it off |
| `n_noise_features` | 0 | an integer from 0 to 200 | Number of `aux_*` columns |
| `dependence_strength` | 1 | 0 to 1 | For each of the five coupled features of the DAG, the probability that a policy's value follows its actual parent, independently across features; otherwise the parent is a ghost drawn from the parent's marginal |
| `full_year_share` | 0.25 | 0 to 1 | Probability that a policy has a full year of exposure |
| `target_sev` | 2000 | 0.000001 to 1 000 000 000 | Claim-weighted mean of the true mean severity `mu_true` on the reference sample |
| `sev_signal_strength` | 0.3 | above 0, at most 3 | Standard deviation of `log(mu)` on the reference sample |
| `severity_family` | `gamma` | `gamma` or `lognormal` | Body of the claim-size distribution |
| `tail_prob` | 0 | 0 to 0.5 | Probability of the Pareto tail; 0 switches it off |
| `tail_alpha` | 2.5 | above 1, at most 20 | Pareto index of the tail |
| `freq_sev_dependence` | 0 | −1 to 1 | Exponent `rho`: claim amounts scale with `Theta**rho`, where `Theta` is the frailty shared with the counts |
| `n_vehicle_models` | 0 | 0 or an integer from 24 to 2000 | Number of vehicle models over the 12 brands |
| `vehicle_model_weight` | 0 | 0 to 4 | Nominal weight of the vehicle-model component |
| `n_postcodes` | 0 | 0 or an integer from 200 to 5000 | Number of postcodes |
| `spatial_range` | 0.15 | 0.02 to 0.5 | Matérn range of the postcode field in units of the square root of the country area |
| `postcode_weight` | 0 | 0 to 4 | Nominal weight of the postcode component |
| `covariate_drift` | 0 | 0 to 1 | Drift of the feature mix over calendar time; 0 switches it off |
| `concept_drift` | 0 | 0 to 1 | Drift of the true frequency over calendar time; 0 switches it off |
| `inflation` | 0 | 0 to 1 | Annual claims inflation of the severity; 0 switches it off |
| `missing_rate` | 0 | 0 to 0.5 | For every eligible column, the probability that a policy's cell is missing in the observed data, on average over the canonical population; 0 switches it off |
| `missing_mechanism` | `MCAR` | `MCAR`, `MAR` or `MNAR` | How the missingness probability depends on the policy |
| `error_rate` | 0 | 0 to 1 | Probability that an eligible cell is selected for an input error; 0 switches it off |
| `duplicate_rate` | 0 | 0 to 1 | Probability that a policy has one zero-claim copy record; 0 switches it off |
| `exposure_error_rate` | 0 | 0 to 1 | Probability that a policy's recorded exposure is an artefact; 0 switches it off |
:::

Three rules tie knobs together. A positive weight of `inter` needs at least one interaction term. A positive weight of the vehicle models or of the postcodes needs a positive number of them. With a positive `frailty_var`, `freq_sev_dependence` must be larger than −0.5 divided by `frailty_var`.
