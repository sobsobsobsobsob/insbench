# Calibration targets

**No number in this file has a source, except the freMTPL2 aggregates
of the v0.4 section** (D-132; see
[v0.4: data defects and level 4](#v04-data-defects-and-level-4)). Every
other target below is a design choice of the generator (see
[spec.md](spec.md)), frozen for insbench 1.x by the owner's decision of
2026-12-17 (D-177): chosen
to be plausible for a motor portfolio but not taken from published statistics
or from real data. Read them as assumptions of the generator, not as facts
about any real portfolio. Replacing an unsourced value with a sourced one,
or choosing a target where none exists, needs a new major version and a new
suite (see [Stability](stability.md) and [Limitations](limitations.md)).

Every number the generator is calibrated to is listed here with its source
(invariant 5). Calibration uses **aggregates only**: published figures, or
figures computed locally from open datasets. Row-level real data is never
committed to the repository or used in tests, and the scripts that compute
aggregates download data to a cache outside the repository.

Status values (from v1.0, D-177): **sourced** (the value is set from a
cited source; source and computation are recorded), **frozen, no source**
(a design choice of the generator without a source, frozen for insbench
1.x by the owner's decision of 2026-12-17; another choice needs a new
major version and a new suite), **not calibrated** (no target exists; the
achieved values of generated portfolios are reported only).

A qualifier after a semicolon, or a decision in brackets, says how the value was set;
**tuned** marks a value chosen or kept by a tuning rule on the tuning worlds
`dgp_seed` 0–99. Until v0.4 the unsourced values had the status
*provisional* or *needs source* (D-091, D-132); spec §1–§13 keep their
marks *(prov.)* as the record of their stages (spec §14.12.6).

The constants of v0.3 (vehicle models, postcodes, calendar time and drift;
spec §12) are listed in
[v0.3: vehicle models, postcodes and calendar time](#v03-vehicle-models-postcodes-and-calendar-time),
and those of v0.4 (data defects, the freMTPL2 aggregates and level 4;
spec §13) in [v0.4: data defects and level 4](#v04-data-defects-and-level-4).

## Portfolio-level targets

| Quantity | Target | Status | Source | How computed |
| --- | --- | --- | --- | --- |
| Claim frequency (ΣN / Σe) | 0.10 per year (knob `target_freq`, all levels) | frozen, no source | — | — |
| Share of policies with ≥ 1 claim | none (generated portfolios: 5.25, 4.99 and 5.10 % at levels 0, 1 and 2 for `dgp_seed` 0, `seed` 0; medians 5.13–5.26 % by level, range 4.99–5.36 %, over `dgp_seed` 0–19 with `seed` = `dgp_seed`; see the two tables below) | not calibrated | — | — |
| Mean exposure | 0.5570 years (exact, at `full_year_share` 0.25; spec §4.5) | frozen, no source | — | — |
| Share of full-year policies | 0.25 (knob `full_year_share`) | frozen, no source | — | — |
| sd of log λ | 0.6 at every level (knob `signal_strength`) | frozen, no source | — | — |
| Frailty variance | 0.1 at level 0, 0.3 at levels 1 and 2 (knob `frailty_var`) | frozen, no source | — | — |
| Mean severity (claim-weighted mean of `mu_true` on R; ΣS / ΣN in a portfolio) | 2 000 currency units (knob `target_sev`, all levels); chosen by the owner on 2026-12-12 without a source (D-064) | frozen, no source | — | — |
| Pure premium (exposure-weighted mean of `pp_true` on R) | 200 per year, implied by `target_freq` × `target_sev` (not a knob) | frozen, no source | — | — |
| sd of log `mu_true` | 0.3 at every level (knob `sev_signal_strength`) | frozen, no source | — | — |
| Claim-size body | gamma (knob `severity_family`) with shape κ = 1 (`GAMMA_SHAPE`, an exponential body); the lognormal alternative has σ = √log 2 ≈ 0.8326 (`LOGNORMAL_SIGMA`); both have mean 1 and coefficient of variation 1 (D-066) | frozen, no source | — | — |
| Probability of the Pareto tail | 0, no tail (knob `tail_prob`) | frozen, no source | — | — |
| Pareto index | 2.5 (knob `tail_alpha`; used only when `tail_prob` > 0) | frozen, no source | — | — |
| Frequency–severity dependence ρ | 0 (knob `freq_sev_dependence`) | frozen, no source | — | — |
| Claim-amount quantiles, CV and share of the largest claims | none (generated portfolios: see "Severity: achieved statistics of generated portfolios") | not calibrated | — | — |
| Correlation of log λ and log `mu_true` over policies | none (generated portfolios: medians 0.54–0.73 by level, range 0.35–0.88; see below) | not calibrated | — | — |

`signal_strength` is 0.6 at every level; the value 0.45 that D-028 gave
level 1 is reverted (D-053). The weights of the level presets are set so
that the ceiling criteria of spec §9 hold on the tuning worlds (D-053,
D-057). They are properties of the benchmark, not statements about real
portfolios. The severity rows have the same status: the owner chose
`target_sev` as a working scale, and `sev_signal_strength`, the tail and
dependence defaults and the body constants are working values of spec §10,
none taken from published statistics or real data. So are the severity
directions (those of the frequency with density reversed, D-065) and the
shape anchors that the severity shares with the frequency.

Level 3 has level 2's values of these knobs (spec §12.7). Under drift,
`target_freq`, `signal_strength` and `target_sev` hold on the reference
sample, which describes the start of the calendar window, not the drifting
portfolio (spec §11, §12.8); see the v0.3 section below. Level 4 has level
3's values of these knobs except `tail_prob` 0.05 (spec §13.10); see the
v0.4 section below.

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
| `driver_age` | mean, sd, share < 25, share > 70 | mean 45.58, sd 14.27 | frozen, no source; the current generator value is the frozen value | — | — |
| `licence_years` | relation to age | mean 25.11, corr(age, licence) 0.980 | frozen, no source; the current generator value is the frozen value | — | — |
| `bonus_malus` | share at minimum (50), quantiles | 63.85 % at 50, 90th percentile 76, mean 57.40 | frozen, no source; the current generator value is the frozen value | — | — |
| `vehicle_age` | mean, share 0, quantiles | mean 6.68, sd 5.593 | frozen, no source; the current generator value is the frozen value | — | — |
| `vehicle_power` | distribution over 4–15 | mean 6.47, sd 1.463 | frozen, no source; the current generator value is the frozen value | — | — |
| `vehicle_brand` | level shares | spec §4.2 | frozen, no source; the current generator value is the frozen value | — | — |
| `fuel` | diesel / petrol / hybrid shares | 49.88 / 45.45 / 4.67 % | frozen, no source; the current generator value is the frozen value | — | — |
| `region` | level shares | $\Pr(r) \propto r^{-0.8}$ | frozen, no source; the current generator value is the frozen value | — | — |
| `density` | median, 5 % and 95 % quantiles | 261.7; 16.2 and 4 603 | frozen, no source; the current generator value is the frozen value | — | — |
| `area` | level shares | A–F 18.49 / 26.18 / 17.98 / 23.73 / 12.23 / 1.39 % | frozen, no source; the current generator value is the frozen value | — | — |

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

The same statistics at level 3 are in "Level 3: tuning record and achieved
statistics" (v0.3 section below), and those of level 4, over `dgp_seed`
0–19, in "Level 4: tuning record and achieved statistics" (v0.4 section).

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
(status: not calibrated).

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

At levels 0–2 the shares `vehicle_model` and `postcode` of v0.3 are 0. The
five shares at level 3, over `dgp_seed` 0–99, are in "Level 3: tuning record
and achieved statistics" (v0.3 section below).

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

## Severity: achieved statistics of generated portfolios

**These are properties of the generator, not facts about real portfolios.**
No number in this section has been compared with a sourced aggregate, and
none is a calibration target. They show what the unsourced severity
settings of the table above (`frozen, no source`) produce, so that the
owner and reviewers can judge them against published figures once there are
any.

Produced by `benchmarks/realism.py` with its defaults
(`python benchmarks/realism.py run realism.jsonl --workers 3`; the number of
workers changes only the time): levels 0, 1 and 2, the tuning worlds
`dgp_seed` 0–19 with `seed` = `dgp_seed`, 200,000 policies, all policies of
each task (no split), insbench 0.1.0.dev0 (the v0.2 development branch) and
numpy 2.5.3. Cells are the median over the 20 worlds with the minimum and
maximum in brackets. The tables below copy rows of `realism.py summary`
with its labels and formats. Four severity settings, each a set of knob
overrides applied at every level:

| Setting | Overrides | Why |
| --- | --- | --- |
| `default` | none: gamma body, no tail, ρ = 0 | the level presets |
| `lognormal_tail` | `severity_family` lognormal, `tail_prob` 0.05, `tail_alpha` 2.5, `freq_sev_dependence` 0.5 | second setting of the v0.2 acceptance protocol (spec §10.10) |
| `gamma_tail` | `severity_family` gamma, `tail_prob` 0.05, `tail_alpha` 2.2, `freq_sev_dependence` −0.5 | third setting of the acceptance protocol |
| `heavy_tail` | `severity_family` gamma, `tail_prob` 0.05, `tail_alpha` 1.5 | a Pareto index below 2 (infinite variance in the continuous distribution; the sampled amounts come from a grid of 2⁵² keys whose tail stops at the 1 − 2⁻⁵³ quantile, D-067, so their variance is finite but huge) |

The run (240 tasks) took 97 s of wall time on a laptop with three worker
processes, which slow each other down: a task took a median 1.17 s and a
mean 1.19 s. In one process the same run takes about 3 minutes (184 s of
wall time, of which the tasks take 183 s): a median 0.66 s and a mean
0.76 s per task, of which generation takes a median 0.42 s and a mean
0.53 s (about 0.23 s at level 0 and 0.93 s at level 2) and the statistics
about 0.24 s.

**Statistics that do not depend on the severity setting.** The severity
knobs leave the policies, λ and the claim counts unchanged (spec §10.2), and
`mu_true` is the same for every family, tail and ρ (the intercept γ₀
absorbs the factor 1 + ρφ, spec §10.3), so these rows are identical in the
four settings up to rounding (the raw values differ by at most 2.1·10⁻¹⁵ in
relative terms). The exposure rows are also identical at the three levels:
the exposure depends only on `seed` and `full_year_share` (spec §4.5).
Expected severity and pure premium weight the policies by eλ and e; spreads
and the correlation of the truth are over the policies, unweighted; the
oracle Ginis are those of `Task.evaluate`, `Task.evaluate_severity` and
`Task.evaluate_pure_premium` with the truth as prediction (weights e, eλ and
e).

| Statistic | Target | Level 0 | Level 1 | Level 2 |
| --- | ---: | ---: | ---: | ---: |
| Claims |  | 11,174 [11,042, 11,386] | 11,214 [10,917, 11,362] | 11,140 [10,860, 11,280] |
| Claim frequency ΣN / Σe | 0.1000 | 0.1003 [0.0992, 0.1021] | 0.1007 [0.0980, 0.1020] | 0.1000 [0.0975, 0.1012] |
| Expected frequency Σeλ / Σe | 0.1000 | 0.1001 [0.0995, 0.1006] | 0.1000 [0.0993, 0.1008] | 0.1000 [0.0991, 0.1006] |
| Share of policies with ≥ 1 claim |  | 5.26 % [5.17 %, 5.36 %] | 5.13 % [4.99 %, 5.25 %] | 5.17 % [5.03 %, 5.25 %] |
| Mean exposure Σe / n (years) | 0.5570 | 0.5569 [0.5557, 0.5583] | 0.5569 [0.5557, 0.5583] | 0.5569 [0.5557, 0.5583] |
| Share of full-year policies | 25.00 % | 24.99 % [24.87 %, 25.17 %] | 24.99 % [24.87 %, 25.17 %] | 24.99 % [24.87 %, 25.17 %] |
| Expected severity Σeλ·mu_true / Σeλ | 2,000 | 2,000 [1,993, 2,009] | 2,001 [1,987, 2,018] | 2,000 [1,991, 2,014] |
| Expected pure premium Σe·pp_true / Σe | 200.0 | 200.4 [198.3, 202.1] | 200.1 [197.3, 203.1] | 199.9 [197.2, 202.5] |
| sd of log λ | 0.600 | 0.600 [0.597, 0.603] | 0.601 [0.595, 0.603] | 0.601 [0.596, 0.602] |
| sd of log mu_true | 0.300 | 0.300 [0.298, 0.301] | 0.300 [0.298, 0.302] | 0.300 [0.298, 0.302] |
| sd of log pp_true |  | 0.841 [0.779, 0.872] | 0.845 [0.821, 0.881] | 0.802 [0.759, 0.826] |
| corr(log λ, log mu_true) |  | 0.714 [0.441, 0.882] | 0.731 [0.609, 0.883] | 0.540 [0.350, 0.652] |
| Oracle Gini, frequency |  | 0.340 [0.326, 0.352] | 0.376 [0.364, 0.398] | 0.349 [0.328, 0.382] |
| Oracle Gini, severity |  | 0.186 [0.166, 0.200] | 0.234 [0.221, 0.257] | 0.201 [0.179, 0.222] |
| Oracle Gini, pure premium |  | 0.469 [0.421, 0.501] | 0.555 [0.526, 0.602] | 0.483 [0.454, 0.527] |

**Claim amounts.** One table per setting. The observed severity is ΣS / ΣN,
the observed pure premium ΣS / Σe; "observed / expected" divides them by the
expected severity and pure premium of the same portfolio (table above).
Quantiles interpolate linearly between order statistics (numpy's default);
"largest 1 %" are the ⌈M/100⌉ largest of the M claims; the CV is the
standard deviation of the amounts (divisor n) over their mean. These are
sample CVs, whose median falls well below the population CV when α < 4
because rare large claims dominate the sample CV: the claim amounts of
`lognormal_tail` and `gamma_tail` have population CVs of about 1.5–1.6 and
2.2–2.4 by level (the CV of the claim-size distribution over the keys, 1.34
and 2.02 by spec §10.4, combined with the spread of `mu_true` and of the
frailty factor g), against sample medians of 1.35–1.39 and 1.68–1.70. The
last three rows are over the policies with at least one claim
(9,981–10,727 per task, of which 564–907 have two or more): the
correlation of the claim count N with the mean amount S/N; the same with
S/(N·mu_true), which removes the features; and the observed over expected
severity (ΣS / ΣN·mu_true) of the policies with N ≥ 2 divided by that of
the policies with N = 1.

`default` (gamma body, no tail, ρ = 0):

| Statistic | Target | Level 0 | Level 1 | Level 2 |
| --- | ---: | ---: | ---: | ---: |
| Observed severity ΣS / ΣN | 2,000 | 2,008 [1,986, 2,032] | 2,006 [1,975, 2,042] | 2,007 [1,984, 2,057] |
| Observed / expected severity |  | 1.003 [0.995, 1.016] | 1.002 [0.987, 1.023] | 1.003 [0.994, 1.021] |
| Median claim amount |  | 1,301 [1,257, 1,336] | 1,241 [1,205, 1,281] | 1,285 [1,246, 1,315] |
| 75 % quantile |  | 2,700 [2,637, 2,765] | 2,625 [2,585, 2,684] | 2,669 [2,604, 2,775] |
| 90 % quantile |  | 4,712 [4,577, 4,792] | 4,721 [4,592, 4,833] | 4,690 [4,571, 4,775] |
| 95 % quantile |  | 6,325 [6,169, 6,520] | 6,506 [6,307, 6,679] | 6,370 [6,185, 6,548] |
| 99 % quantile |  | 10,495 [9,872, 10,883] | 11,169 [10,524, 12,185] | 10,790 [10,535, 11,409] |
| 99.9 % quantile |  | 17,153 [15,441, 20,005] | 19,041 [17,390, 24,150] | 18,430 [16,828, 20,583] |
| CV of claim amounts |  | 1.10 [1.08, 1.15] | 1.17 [1.12, 1.24] | 1.13 [1.10, 1.17] |
| Share of total from largest 1 % of claims |  | 6.68 % [6.29 %, 7.10 %] | 7.39 % [6.75 %, 8.08 %] | 7.04 % [6.49 %, 7.44 %] |
| Share of total from largest 0.1 % of claims |  | 1.08 % [0.94 %, 1.26 %] | 1.20 % [1.00 %, 1.54 %] | 1.14 % [0.97 %, 1.26 %] |
| Largest claim share |  | 0.12 % [0.09 %, 0.16 %] | 0.13 % [0.10 %, 0.20 %] | 0.13 % [0.10 %, 0.18 %] |
| Observed pure premium ΣS / Σe | 200.0 | 201.8 [198.7, 206.9] | 201.6 [193.7, 207.1] | 201.2 [195.6, 206.8] |
| Observed / expected pure premium |  | 1.007 [0.994, 1.029] | 1.008 [0.968, 1.025] | 1.003 [0.978, 1.035] |
| corr(N, S/N) |  | 0.035 [0.012, 0.069] | 0.083 [0.055, 0.120] | 0.045 [0.029, 0.074] |
| corr(N, S/(N·mu_true)) |  | −0.003 [−0.011, 0.018] | −0.001 [−0.015, 0.009] | 0.003 [−0.014, 0.008] |
| Obs./exp. severity, N ≥ 2 vs N = 1 |  | 0.993 [0.966, 1.077] | 1.001 [0.952, 1.034] | 1.011 [0.941, 1.044] |

`lognormal_tail` (lognormal body, `tail_prob` 0.05, `tail_alpha` 2.5, ρ = 0.5):

| Statistic | Target | Level 0 | Level 1 | Level 2 |
| --- | ---: | ---: | ---: | ---: |
| Observed severity ΣS / ΣN | 2,000 | 2,007 [1,981, 2,097] | 2,007 [1,949, 2,126] | 2,003 [1,958, 2,072] |
| Observed / expected severity |  | 1.003 [0.993, 1.047] | 1.001 [0.975, 1.062] | 1.003 [0.981, 1.029] |
| Median claim amount |  | 1,302 [1,256, 1,324] | 1,227 [1,193, 1,257] | 1,259 [1,230, 1,288] |
| 75 % quantile |  | 2,396 [2,347, 2,463] | 2,364 [2,315, 2,433] | 2,371 [2,311, 2,443] |
| 90 % quantile |  | 4,182 [4,046, 4,256] | 4,245 [4,137, 4,349] | 4,232 [4,115, 4,275] |
| 95 % quantile |  | 5,806 [5,629, 6,067] | 6,084 [5,966, 6,271] | 5,991 [5,709, 6,092] |
| 99 % quantile |  | 11,334 [10,602, 12,246] | 12,283 [11,253, 13,163] | 12,003 [11,483, 12,705] |
| 99.9 % quantile |  | 29,178 [22,501, 38,667] | 30,270 [25,655, 40,092] | 29,854 [24,941, 39,625] |
| CV of claim amounts |  | 1.37 [1.18, 3.53] | 1.39 [1.28, 6.04] | 1.35 [1.27, 2.32] |
| Share of total from largest 1 % of claims |  | 9.64 % [8.48 %, 12.49 %] | 10.00 % [9.09 %, 14.95 %] | 9.74 % [9.24 %, 11.46 %] |
| Share of total from largest 0.1 % of claims |  | 2.42 % [1.59 %, 5.59 %] | 2.42 % [1.72 %, 7.73 %] | 2.36 % [1.74 %, 3.79 %] |
| Largest claim share |  | 0.43 % [0.14 %, 3.10 %] | 0.34 % [0.19 %, 5.63 %] | 0.37 % [0.24 %, 1.86 %] |
| Observed pure premium ΣS / Σe | 200.0 | 201.5 [196.8, 208.0] | 201.4 [191.7, 211.5] | 200.7 [193.2, 208.4] |
| Observed / expected pure premium |  | 1.007 [0.993, 1.037] | 1.008 [0.958, 1.049] | 1.001 [0.970, 1.029] |
| corr(N, S/N) |  | 0.034 [0.018, 0.080] | 0.099 [0.054, 0.132] | 0.064 [0.038, 0.085] |
| corr(N, S/(N·mu_true)) |  | 0.005 [−0.002, 0.027] | 0.021 [0.006, 0.038] | 0.024 [0.010, 0.037] |
| Obs./exp. severity, N ≥ 2 vs N = 1 |  | 1.024 [0.979, 1.128] | 1.101 [1.031, 1.395] | 1.123 [1.070, 1.193] |

`gamma_tail` (gamma body, `tail_prob` 0.05, `tail_alpha` 2.2, ρ = −0.5):

| Statistic | Target | Level 0 | Level 1 | Level 2 |
| --- | ---: | ---: | ---: | ---: |
| Observed severity ΣS / ΣN | 2,000 | 2,002 [1,968, 2,149] | 1,999 [1,949, 2,138] | 2,013 [1,963, 2,117] |
| Observed / expected severity |  | 1.000 [0.985, 1.073] | 1.000 [0.978, 1.066] | 1.006 [0.984, 1.056] |
| Median claim amount |  | 1,188 [1,156, 1,225] | 1,101 [1,071, 1,151] | 1,152 [1,098, 1,173] |
| 75 % quantile |  | 2,493 [2,442, 2,546] | 2,389 [2,347, 2,439] | 2,435 [2,399, 2,527] |
| 90 % quantile |  | 4,440 [4,281, 4,588] | 4,516 [4,368, 4,597] | 4,475 [4,330, 4,582] |
| 95 % quantile |  | 6,211 [6,049, 6,414] | 6,497 [6,367, 6,755] | 6,372 [6,216, 6,549] |
| 99 % quantile |  | 12,496 [11,652, 13,743] | 13,382 [12,783, 15,060] | 13,271 [12,460, 14,159] |
| 99.9 % quantile |  | 34,467 [28,960, 48,482] | 37,834 [32,404, 47,897] | 39,240 [31,840, 47,373] |
| CV of claim amounts |  | 1.68 [1.36, 6.22] | 1.70 [1.56, 5.90] | 1.69 [1.51, 4.65] |
| Share of total from largest 1 % of claims |  | 11.42 % [9.81 %, 16.28 %] | 11.99 % [11.06 %, 17.45 %] | 12.12 % [10.66 %, 15.16 %] |
| Share of total from largest 0.1 % of claims |  | 3.29 % [1.98 %, 8.59 %] | 3.20 % [2.50 %, 8.51 %] | 3.30 % [2.34 %, 7.02 %] |
| Largest claim share |  | 0.62 % [0.23 %, 5.74 %] | 0.55 % [0.38 %, 5.44 %] | 0.55 % [0.31 %, 4.21 %] |
| Observed pure premium ΣS / Σe | 200.0 | 201.5 [195.7, 213.1] | 201.7 [191.9, 216.2] | 202.3 [193.6, 208.9] |
| Observed / expected pure premium |  | 1.006 [0.987, 1.063] | 1.005 [0.967, 1.074] | 1.009 [0.972, 1.035] |
| corr(N, S/N) |  | 0.013 [0.000, 0.056] | 0.032 [0.008, 0.054] | 0.006 [0.000, 0.027] |
| corr(N, S/(N·mu_true)) |  | −0.009 [−0.016, 0.010] | −0.019 [−0.031, 0.011] | −0.019 [−0.026, −0.003] |
| Obs./exp. severity, N ≥ 2 vs N = 1 |  | 0.932 [0.880, 1.072] | 0.882 [0.810, 1.172] | 0.872 [0.823, 0.968] |

`heavy_tail` (gamma body, `tail_prob` 0.05, `tail_alpha` 1.5, ρ = 0):

| Statistic | Target | Level 0 | Level 1 | Level 2 |
| --- | ---: | ---: | ---: | ---: |
| Observed severity ΣS / ΣN | 2,000 | 1,978 [1,853, 3,371] | 1,949 [1,831, 3,787] | 1,958 [1,842, 2,885] |
| Observed / expected severity |  | 0.988 [0.929, 1.683] | 0.976 [0.918, 1.892] | 0.979 [0.923, 1.439] |
| Median claim amount |  | 1,041 [1,006, 1,069] | 993 [965, 1,026] | 1,028 [997, 1,053] |
| 75 % quantile |  | 2,161 [2,111, 2,212] | 2,100 [2,068, 2,148] | 2,136 [2,084, 2,221] |
| 90 % quantile |  | 3,819 [3,701, 3,915] | 3,885 [3,752, 3,970] | 3,809 [3,710, 3,863] |
| 95 % quantile |  | 5,427 [5,272, 5,672] | 5,711 [5,490, 5,927] | 5,530 [5,319, 5,733] |
| 99 % quantile |  | 13,994 [13,272, 16,735] | 14,278 [13,159, 16,253] | 14,553 [13,512, 16,354] |
| 99.9 % quantile |  | 69,884 [48,231, 106,360] | 70,192 [45,079, 101,475] | 69,520 [48,326, 95,412] |
| CV of claim amounts |  | 3.73 [1.91, 42.64] | 3.22 [2.14, 50.82] | 3.23 [2.03, 32.90] |
| Share of total from largest 1 % of claims |  | 20.23 % [15.29 %, 52.55 %] | 19.82 % [15.86 %, 58.12 %] | 19.60 % [15.75 %, 44.33 %] |
| Share of total from largest 0.1 % of claims |  | 8.64 % [3.71 %, 45.72 %] | 8.09 % [4.42 %, 52.01 %] | 7.88 % [3.96 %, 36.63 %] |
| Largest claim share |  | 2.48 % [0.41 %, 40.52 %] | 1.57 % [0.68 %, 48.36 %] | 1.77 % [0.62 %, 31.50 %] |
| Observed pure premium ΣS / Σe | 200.0 | 198.1 [184.1, 334.3] | 195.1 [180.2, 375.4] | 196.9 [181.7, 281.4] |
| Observed / expected pure premium |  | 0.989 [0.929, 1.668] | 0.981 [0.909, 1.869] | 0.985 [0.912, 1.399] |
| corr(N, S/N) |  | 0.005 [−0.002, 0.055] | 0.029 [0.004, 0.051] | 0.016 [0.000, 0.034] |
| corr(N, S/(N·mu_true)) |  | −0.004 [−0.009, 0.021] | −0.004 [−0.011, 0.028] | −0.002 [−0.005, 0.024] |
| Obs./exp. severity, N ≥ 2 vs N = 1 |  | 0.943 [0.561, 1.264] | 0.949 [0.835, 5.924] | 0.977 [0.755, 1.335] |

What the tables show about the generator:

- **Level of the severity.** With `tail_alpha` > 2 the median of ΣS / ΣN
  over worlds is within 0.7 % of the expected severity at every level. A
  single portfolio of about 11,000 claims scatters more: by up to 2.3 %
  without a tail and up to 7.3 % with one (the v0.2 acceptance check of
  ±5 % uses 1,000,000 policies, about 56,000 claims, spec §10.10). With
  `tail_alpha` 1.5 (infinite variance in the continuous distribution, a
  finite but huge one over the keys) the observed severity is usually below
  its expectation (medians 0.976–0.988) and occasionally far above it (up to
  1.89 times), and one claim can carry almost half of the total amount (up
  to 48 %). That is how sample means of such a tail behave (D-067); the
  expected amount is still `mu_true`.
- **Shape.** The ratios below are of the medians in the tables. Without a
  tail the median claim is 0.62–0.65 of the mean, the 99 % quantile 5.2–5.6
  times the mean and the largest 1 % of claims carry 6.7–7.4 % of the total
  amount (CV 1.10–1.17: the exponential body has CV 1, the spread of
  `mu_true` adds the rest). A tail with `tail_prob` 0.05 raises the 99.9 %
  quantile from 8.5–9.5 times the mean to 14.5–15.1 times with
  `tail_alpha` 2.5 (lognormal body) and 17.2–19.5 times with `tail_alpha`
  2.2 (gamma body), and the share of the largest 1 % to 9.6–10.0 % and
  11.4–12.1 %; with `tail_alpha` 1.5 the 99.9 % quantile is 35–36 times the
  mean and the largest 1 % carry 19.6–20.2 %.
- **Frequency and severity relativities are strongly correlated.**
  corr(log λ, log `mu_true`) over the policies is 0.71, 0.73 and 0.54 at
  levels 0, 1 and 2 (medians; 0.35–0.88 over worlds and levels; the medians
  on the reference sample R are the same to two decimals). Five of the six
  severity directions are those of the frequency and the monotone shapes
  share their anchors (D-065); only the random draws of the components
  (coefficients, shapes, steps, interaction terms and signs) come from
  independent streams. As a result sd of log `pp_true` is
  0.80–0.85, against √(0.6² + 0.3²) = 0.67 for uncorrelated relativities;
  the policy average of `mu_true` on R is well below its claim-weighted mean
  of 2 000 (medians 1 730, 1 565 and 1 722 at levels 0, 1 and 2); and the
  raw corr(N, S/N) is positive even with ρ = 0. Whether real motor
  portfolios have frequency and severity relativities this strongly aligned
  has no source here; it is a question for the owner and a candidate
  aggregate (below).
- **Dependence through the frailty.** With ρ = 0 the features explain the
  whole link between count and size. In `default`, corr(N, S/(N·mu_true))
  is 0 within its sampling error (about 0.01), and the severity of
  multi-claim policies relative to single-claim ones has means
  1.002 ± 0.007, 0.995 ± 0.006 and 1.004 ± 0.006 over the 20 worlds at
  levels 0, 1 and 2 (± one standard error). In `heavy_tail`, also with
  ρ = 0, the means are noisy: 0.945 ± 0.032, 1.213 ± 0.249 and
  0.999 ± 0.027; at level 1 one world has 5.92, because its largest claim,
  48 % of the total amount, fell on a policy with two claims. Given N
  claims the frailty is gamma with shape 1/φ + N, so two claims against one
  raise the expected g by (1/φ + 1 + ρ)/(1/φ + 1): 1.045 at level 0
  (φ = 0.1) and 1.115 at levels 1 and 2 (φ = 0.3) for ρ = 0.5, 0.955 and
  0.885 for ρ = −0.5. This value leaves out the policies with three or more
  claims and the rate 1/φ + eλ of the frailty given N, which is larger for
  the multi-claim policies. Each effect is sizeable, but they nearly
  cancel: for ρ = 0.5, adding the policies with three or more claims raises
  the value by 0.56 %, 2.84 % and 2.15 % at levels 0, 1 and 2, and adding
  the rate then lowers it by 0.44 %, 2.64 % and 1.93 % (for ρ = −0.5 the
  signs reverse and the sizes are about the same). The exact expectation
  (negative binomial counts given eλ, the full gamma posterior of the
  frailty, all N; averaged over the 20 worlds) is about 1.0467, 1.1167 and
  1.1174 at levels 0, 1 and 2 for ρ = 0.5 and 0.9534, 0.8835 and 0.8831 for
  ρ = −0.5. With a tail the ratio is skewed to the right over worlds: the
  medians in the tables lie below the means (equal to three decimals at
  level 2 of `lognormal_tail`). The comparison therefore uses its mean ±
  one standard error over the 20 worlds: 1.040 ± 0.010 at level 0 and
  1.117 ± 0.018 and 1.123 ± 0.008 at levels 1 and 2 for ρ = 0.5
  (`lognormal_tail`; theory 1.045 and 1.115), and 0.944 ± 0.011,
  0.889 ± 0.018 and 0.886 ± 0.009 for ρ = −0.5 (`gamma_tail`; theory 0.955
  and 0.885), each within one standard error of the theory value and within
  0.86 standard errors of the exact expectation. Single worlds scatter
  widely because only 564–907 policies have two or more claims.
  `realism.py summary` prints these means and standard errors below each
  table.

## v0.3: vehicle models, postcodes and calendar time

**No constant in this section has a source either.** Spec §12 marks each of
them *(prov.)*: by the owner's decision D-091 a constant without a source was
provisional, and spec §11 listed them as open items; from v1.0 each has the
status `frozen, no source` (D-177; spec §14.12, row 19). None of them is
calibrated, and replacing one with a sourced value needs a new major
version and a new suite, as for the rest of this file. They are of three
kinds:

- **structural constants** of the generator: fixed in the code and the same
  in every world (D-020); no tuning rule changes them;
- **tuned values**: the level-3 preset (D-098) and the drift settings
  (D-107; κ from the continuation of its candidate list, D-125), set by the
  tuning rules of spec §12.7 and §12.12 on the tuning worlds `dgp_seed` 0–99 with `seed` 0 (D-090, D-023). The rules size
  them so that the v0.3 criteria hold with a margin. Like the weights of
  levels 0–2 (above), they are properties of the benchmark, not statements
  about real portfolios. No acceptance world (`dgp_seed` 1000–1019 or
  2000–2019) was used;
- **thresholds of the tuning rules**: properties of the protocol, not of
  portfolios.

Status values as above; the qualifier **tuned** means that the value was
chosen or kept by a tuning rule on `dgp_seed` 0–99 (D-090). Paths are
relative to the repository root. The calendar of spec §12.8 (`ORIGIN`
2021-01-01, 1,826 start days, years of 365 days, a horizon of 6 years;
`insbench/timeline.py`) is fixed and is not a calibration claim, so it is not
listed. Candidate sources are described in "Candidate sources (not yet
used)" below.

### Vehicle models

Spec §12.4 (D-094). The severity has its own vehicle-model effect, built in
the same way from independent draws and with the same weight (D-108); it has
no constant of its own.

| Constant | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Allocation of models to brands | Webster's method (Sainte-Laguë) over the brand shares of spec §4.2, at least 2 models per brand | `MIN_MODELS_PER_BRAND` = 2 and `vehicle_model_catalogue` in `insbench/portfolio.py` | the number of models $m_b$ of each brand: from 69 (B01) down to 6 (B12) at 400 models | frozen, no source | models per make in vehicle-registration statistics |
| Popularity within a brand | Zipf exponent 1: $p(k \mid b) \propto 1/k$ | `MODEL_ZIPF_EXPONENT` = 1.0 in `insbench/portfolio.py` | how strongly the policies of a brand concentrate on its popular models: at 400 models the top 10 % of the models hold 48 % of the policies, and `B01-001` holds 3.6 % | frozen, no source | registrations or fleet counts by make and model |
| `n_vehicle_models` | 400 at level 3 (default 0, no column) | `_LEVEL_3_KNOBS` in `insbench/config.py` | the number of vehicle models; at 160,000 training policies a model expects 22 training claims on average and 10.4 in the median (spec §12.4, §12.7) | frozen, no source; fixed by the tuning rule before tuning (D-098) | models with policies in a motor portfolio; registration statistics |
| `vehicle_model_weight` | 0.15 at level 3 (default 0) | `_LEVEL_3_KNOBS` in `insbench/config.py` | the nominal weight $w_\text{vm}$ of the effect of the model within its brand: sd about 0.18 in $\log\lambda$ (spec §12.6); the share `vehicle_model` is 0.0905 [0.0844, 0.0991] over `dgp_seed` 0–99 (below) | frozen, no source; tuned (D-098) | rating classes of vehicle models (the GDV's type classes, the UK insurance group rating); no open dataset with the vehicle model identified |

### Postcodes and the spatial field

Spec §12.5 (D-095, D-096). The severity has an independent field with the
same family, range and nugget and the same weight (D-108).

| Constant | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| `n_postcodes` | 2000 at level 3 (default 0, no column) | `_LEVEL_3_KNOBS` in `insbench/config.py`; the geometry in `insbench/geography.py` | the number of postcodes; at 160,000 training policies a postcode expects 4.46 training claims on average (median 3.9, smallest 0.86; spec §12.5) | frozen, no source; fixed before tuning and kept (D-098; step 3 below) | the number of postal codes of a country and the policies per code |
| Size tilt $\kappa_s$ | 0.5 | `SIZE_TILT` in `insbench/geography.py` | how much larger the urban postcodes of a region are than its rural ones: in R01 at 2000 postcodes the largest share is 21 times the smallest; at 200,000 policies a postcode expects between 19 and 404 policies (median 88) | frozen, no source | population by postal code or municipality (census counts of national statistical offices, Eurostat's GEOSTAT population grid) |
| Copula correlation $\rho_c$ | 0.95 | `COPULA_CORRELATION` in `insbench/geography.py` | how closely the postcode follows the policy's latent density position within its region: the sd of the log density within a postcode is about 0.34 | frozen, no source | population and area by municipality within postal codes (census): the spread of the log density within a postal code |
| Covariance family | Matérn with smoothness 3/2 | `FAMILY` = `"matern32"` in `insbench/components/spatial.py` | the smoothness of the postcode field over the map | frozen, no source | spatial claim-frequency models fitted to postal-code data (literature); `beMTPL97` |
| Nugget $\nu$ | 0.1 | `NUGGET` in `insbench/components/spatial.py` (and the guard `MIN_EIGENVALUE` = $\nu/4$) | the share of the field's variance that is unstructured (iid per postcode); the positive definiteness of the torus covariance rests on it | frozen, no source | as for the family |
| `spatial_range` $\ell$ | 0.15 (default and level 3; valid 0.02–0.5) | `_V03_DEFAULTS` and `_LEVEL_3_KNOBS` in `insbench/config.py` | the distance, in units of $\sqrt{\text{country area}}$, at which two postcodes have correlation 0.435 (0.13 at $2\ell$); about 6.7 cells at 2000 postcodes, where neighbours have correlation 0.87 | frozen, no source; fixed before tuning (D-098) | as for the family |
| `postcode_weight` | 0.15 at level 3 (default 0) | `_LEVEL_3_KNOBS` in `insbench/config.py` | the nominal weight $w_\text{pc}$ of the effect of the postcode within its region: sd about 0.18 in $\log\lambda$; the share `postcode` is 0.0875 [0.0729, 0.0976] over `dgp_seed` 0–99 (below) | frozen, no source; tuned (D-098) | rating classes of regions (the GDV's regional classes per registration district); spatial models on postal-code data |

### Level 3: tuning record and achieved statistics

The tuning rule of spec §12.7 (D-098) ran on `dgp_seed` 0–99 with `seed` 0
and kept every provisional value of the preset: `n_vehicle_models` 400,
`n_postcodes` 2000, `spatial_range` 0.15 and both weights 0.15.

**Step 1, weights from the shares.** One weight, 0.15, for both effects. The
shares of $\operatorname{Var}_R(\log\lambda)$
(`card.world["reference"]["shares"]`, spec §12.6) over the 100 worlds,
median [min, max]:

| Share | Level 3 |
| --- | --- |
| `linear` | 0.5354 [0.4671, 0.5700] |
| `nonlinear` | 0.0463 [0.0309, 0.0736] |
| `vehicle_model` | 0.0905 [0.0844, 0.0991] |
| `postcode` | 0.0875 [0.0729, 0.0976] |
| `interaction` | 0.2377 [0.2165, 0.2664] |
| `vehicle_model` + `postcode` | 0.1778 [0.1640, 0.1967] |

The rule asks for a smallest sum of at least 0.12 (`TUNING_MIN_HC_SHARE`)
and a median of each share of at least 0.05 (`TUNING_MIN_MEDIAN_SHARE`, both
in `benchmarks/score_table.py`); both hold, so the weights stay at 0.15. The
formula estimate of spec §12.7 (about 0.09 per share, a sum of 0.17–0.18)
agrees. The criterion L3.3 asks for a sum of at least 0.08 in every world.

**Step 2, L3.2.** On worlds 0–19 (`seed` 0, 200,000 policies,
`split("random", 0.2)`), the gap of `PoissonGLMM()` over `PoissonGLM`
without the hc columns is positive in 20 of the 20 worlds: median 0.0803,
smallest 0.0520, sd 0.0131, against the threshold 0.01 *(prov.)*. The L3.1
gap (over the flat `PoissonGLM`) has median 0.5406, smallest 0.4453 and sd
0.0550. `PoissonGLMM` with the spatial prior beats the iid prior in 20 of
the 20 worlds (median 0.0289, smallest 0.0139). Median Scores: 0.6669 for
`PoissonGLMM`, 0.5866 without the hc columns and 0.1323 for the flat GLM.

**Step 3, runtime.** `PoissonGLMM` took 15.1 s and 14.9 s on world 16 (two
runs; 26 penalty updates) and 11.1, 10.2, 7.1 and 8.2 s on worlds 14, 11, 0
and 5, in a single process with two BLAS threads. World 16 is above the
15 s of the rule. Instead of lowering `n_postcodes`, the sparse engine now
builds $X^\top \operatorname{diag}(w) X$ block by block (a lead decision);
at the level-3 size `PoissonGLMM` then takes about 3–8 s, and its results
agree to rounding. So `n_postcodes` stays 2000.

**Achieved statistics** at level 3, `dgp_seed` 0, `seed` 0 and 200,000
policies (`card.calibration["achieved"]`), next to the levels 0–2 of
"Achieved statistics of generated portfolios" above:

| Statistic | Level 3 |
| --- | --- |
| Target frequency / sd of log λ | 0.10 / 0.6 |
| Claims | 11,064 |
| Total exposure (years) | 111,414.3 |
| Observed frequency ΣN / Σe | 0.0993 |
| Expected frequency Σeλ / Σe | 0.0998 |
| Share of policies with ≥ 1 claim | 5.13 % |
| sd of log λ | 0.5999 |
| Gini of the oracle | 0.343 |
| Mean exposure (years) | 0.5571 |
| Share of full-year policies | 25.10 % |
| Vehicle models with policies / with claims | 400 / 399 |
| Postcodes with policies / with claims | 2,000 / 1,910 |
| First and last start date | 2021-01-01, 2025-12-31 |

The exposure rows equal those of levels 0–2: the exposure depends only on
`seed` and `full_year_share`. The shares of this world are 0.5576 linear,
0.0389 non-linear, 0.0863 vehicle model, 0.0874 postcode and 0.2297
interaction.

### Calendar time and drift

Spec §12.8 (D-103, D-104, D-105) and the drift settings of spec §12.12
(D-107). The knobs `covariate_drift` ξ, `concept_drift` ζ and `inflation` r
are 0 in the presets of levels 0 to 3; level 4 sets 0.5, 0.25 and 0.03
(spec §13.10). The drift settings use ξ = 1 and, for the
frequency, ζ = 1: stress settings, not realistic trends (spec §11). The
values at ξ = 1 below are the exact population values of spec §12.8 at the
start times τ = 0 and τ = 5 years.

| Constant | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Driver-age transport | 0.03 per year: $B \mapsto B^{\exp(-0.03\,\xi\tau)}$ | `DRIVER_AGE_DRIFT` in `insbench/timeline.py` | the ageing of the portfolio: mean driver age 45.58 at τ = 0 and 49.04 at τ = 5 | frozen, no source | population and licence-holder statistics by age and year |
| Vehicle-age transport | 0.04 per year: $G \mapsto G\,e^{0.04\,\xi\tau}$ | `VEHICLE_AGE_DRIFT` in `insbench/timeline.py` | the ageing of the fleet: mean vehicle age 6.680 and 8.215 | frozen, no source | fleet age by year (ACEA, Eurostat) |
| Density shift | +0.04 per year in log density | `DENSITY_DRIFT` in `insbench/timeline.py` | the density median: 261.7 and 319.7 | frozen, no source | population density by year (statistical offices) |
| Diesel logit | −0.30 per year, relative to petrol | `DIESEL_DRIFT` in `insbench/timeline.py` | the diesel share: 49.88 % and 17.88 % | frozen, no source | fleet and new registrations by fuel type and year (ACEA, Eurostat, registration authorities) |
| Hybrid logit | +0.50 per year for a new vehicle, decaying as $e^{-V/5}$ in vehicle age $V$ | `HYBRID_DRIFT` = 0.50 and `HYBRID_DRIFT_SCALE` = 5.0 in `insbench/timeline.py` | the hybrid share: 4.67 % and 17.71 %; among vehicles aged 2 or less, 11.3 % and 57.9 % | frozen, no source | as for diesel |
| Level trend κ | −0.12 per year at ζ = 1 | `LEVEL_TREND` in `insbench/timeline.py` (read by `insbench/world.py`; stored in the card as `world["timeline"]["concept_drift"]["kappa"]`) | the trend of the frequency level under concept drift: the exposure-weighted mean of λ on $R$ is `target_freq` at τ = 0 and `target_freq`·$e^{\kappa\zeta T}$ at $T$ = 6 (at ζ = 1, $e^{-0.72} \approx 0.49$ times `target_freq`) | frozen, no source; tuned and confirmed (D-107, with the candidate list continued by D-125; record below) | motor claim frequency by year from insurers' associations or regulators |
| Inflation $r_S$ of setting S | 0.10 per year | `R_S` in `benchmarks/drift_table.py` (the drift test reads `drift_table.SETTINGS`) | `inflation` of the setting of the severity models (ξ 1, ζ 0) | frozen, no source; tuned and confirmed (D-107; record below) | claims-inflation indices: consumer-price sub-indices of vehicle repair and spare parts; average claim cost by year |
| Inflation $r_P$ of setting P | 0.15 per year, with `concept_drift` 0 | `R_P` and `P_CONCEPT_DRIFT` = 0.0 in `benchmarks/drift_table.py` | `inflation` of the setting of the pure-premium models (ξ 1, ζ 0, because κ < 0: a falling frequency and inflation would cancel) | frozen, no source; tuned and confirmed (D-107; record below) | as for $r_S$, with claim frequency by year |

The tuned κ is not −0.06, the provisional placeholder from design toys that
the code and spec §12.8 held before the tuning: none of the eight listed
candidates of the tuning rule was confirmed, and −0.12
is the first candidate of the continuation of the negative candidates in
steps of 0.02 (D-125). $r_S$ and $r_P$ are the first candidates of their
lists that pass the screen, and both are confirmed. All three are sized to
give the drift criterion a margin; they are not estimates of a real
frequency trend or of real claims inflation. κ = −0.12 is a strong stress
trend (D-125); the owner's freeze decision of 2026-12-17 keeps it as a
stress setting with the status `frozen, no source` (D-177; spec §14.12,
row 32).

### Drift settings: tuning record

The tuning rule of spec §12.12 (D-107, D-125). **Step 2, screen**: the
smallest margin $\Delta S$ = Score(random) − Score(out_of_time) over
`dgp_seed` 0–99 (`seed` 0, 200,000 policies, `test_size` 0.2) of the
target's `Null` and of the frozen-time oracle, as "Null / frozen". A
candidate passes if both are at least 0.02 *(prov.)* in every world and at
every level. The candidates are tried in the order of spec §12.12; one that
passes goes on to the confirmation of step 3, and if it is not confirmed the
next one is screened. After the eight listed κ candidates the negative ones
were continued in steps of 0.02 (D-125), starting with −0.12.

| Candidate | Result | Level 0 | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- | --- | --- |
| F, κ = −0.04 | fail | 0.0267 / 0.0205 | 0.0407 / 0.0186 | 0.0314 / 0.0202 | 0.0368 / 0.0211 |
| F, κ = −0.06 | pass | 0.0718 / 0.0376 | 0.0775 / 0.0351 | 0.0596 / 0.0355 | 0.0708 / 0.0388 |
| F, κ = −0.08 | pass | 0.1368 / 0.0659 | 0.1153 / 0.0595 | 0.1246 / 0.0593 | 0.1369 / 0.0661 |
| F, κ = −0.10 | pass | 0.1893 / 0.1064 | 0.1906 / 0.0935 | 0.1925 / 0.0924 | 0.2130 / 0.1039 |
| F, κ = +0.04 | fail | −0.0005 / 0.0173 | 0.0001 / 0.0167 | −0.0000 / 0.0282 | 0.0007 / 0.0267 |
| F, κ = +0.06 | fail | 0.0041 / 0.0354 | 0.0058 / 0.0320 | 0.0068 / 0.0473 | 0.0112 / 0.0450 |
| F, κ = +0.08 | pass | 0.0204 / 0.0598 | 0.0230 / 0.0534 | 0.0276 / 0.0715 | 0.0346 / 0.0704 |
| F, κ = +0.10 | pass | 0.0492 / 0.0890 | 0.0530 / 0.0808 | 0.0523 / 0.0992 | 0.0663 / 0.1027 |
| F, κ = −0.12 (D-125) | pass | 0.3075 / 0.1601 | 0.2712 / 0.1377 | 0.2787 / 0.1355 | 0.2997 / 0.1532 |
| S, $r_S$ = 0.05 | fail | 0.0228 / 0.0878 | 0.0049 / 0.0543 | 0.0118 / 0.0654 | 0.0272 / 0.0741 |
| S, $r_S$ = 0.10 | pass | 0.2503 / 0.3645 | 0.1209 / 0.2208 | 0.1652 / 0.2717 | 0.2373 / 0.3099 |
| P, $r_P$ = 0.10 | fail | 0.0078 / 0.0409 | 0.0046 / 0.0307 | 0.0106 / 0.0347 | 0.0101 / 0.0413 |
| P, $r_P$ = 0.15 | pass | 0.0446 / 0.0887 | 0.0297 / 0.0661 | 0.0515 / 0.0752 | 0.0517 / 0.0895 |

**Step 3, confirmation**: every model of each target fitted on worlds 0–19
(`seed` 0, 200,000 policies, `test_size` 0.2, both splits); the sd of the
paired difference of each model and level estimated on `dgp_seed` 0 with
`seed` 1–20 (neither acceptance worlds nor acceptance seeds; this reading
of D-090 is confirmed by the owner's freeze decision of 2026-12-17, D-177,
spec §14.12.4); confirmed if $\Delta S \ge
4\,\operatorname{sd}$ *(prov.)* for every model in every world. Per
candidate and level, the smallest ratio $\Delta S/\operatorname{sd}$ over the
models and worlds:

| Candidate | Level 0 | Level 1 | Level 2 | Level 3 | Result |
| --- | --- | --- | --- | --- | --- |
| F, κ = −0.06 | 1.6 | 2.4 | 3.3 | 1.6 | not confirmed |
| F, κ = −0.08 | 3.0 | 5.6 | 3.8 | 3.4 | not confirmed |
| F, κ = −0.10 | 3.2 | 4.9 | 6.4 | 4.1 | not confirmed |
| F, κ = +0.08 | 3.4 | 3.5 | 4.3 | 1.0 | not confirmed |
| F, κ = +0.10 | 6.0 | 3.8 | 6.5 | 1.9 | not confirmed |
| F, κ = −0.12 | 4.7 | 5.7 | 5.2 | 4.7 | confirmed |
| S, $r_S$ = 0.10 | 7.8 | 5.0 | 6.0 | 6.9 | confirmed |
| P, $r_P$ = 0.15 | 7.1 | 4.2 | 6.3 | 5.5 | confirmed |

The chosen settings, per model and level: the smallest margin over the 20
worlds (world in brackets), the sd and their ratio.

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

Every model of the chosen settings scores lower out of time in every world
and at every level, and `Oracle` scores 1 on both splits in every row. The
first confirmation run (κ = −0.06) was computed with at most 50 penalty
updates of `PoissonGLMM`; one fit (world 11, level 3, out-of-time split)
stopped there, and with the current limit of 200 (`MAX_UPDATES` in
`insbench/baselines/glmm.py`) it converges at update 57, with Score 0.63073
against 0.63060. At κ = −0.12 no `PoissonGLMM` fit warns. D-107 holds the
full record (the worlds below 4 sd of every candidate that was not
confirmed).

### Expected frequency and severity by start year

Spec §12.8 asks for the trends that the drift implies for the expected
frequency and severity by start year; they depend on the world. From
`card.calibration["achieved"]["by_start_year"]`, the table gives the ratio of
each statistic over the policies that start in 2025 to the same statistic
over those that start in 2021, median [min, max] over the tuning worlds
`dgp_seed` 0–19 with `seed` = `dgp_seed`, at 200,000 policies and at each
level preset plus the overrides of the setting. Over the policies of a start
year, the expected frequency is Σeλ / Σe, the expected severity
Σeλ·`mu_true` / Σeλ and the expected pure premium their product,
Σe·`pp_true` / Σe; under concept drift or inflation these are the period
averages of D-086. "ξ = 1" is `covariate_drift` 1 alone; F, S and P are the
drift settings above, with the library's κ = −0.12 (`LEVEL_TREND`, read
when each world is built). Only setting F depends on κ: the rows of ξ = 1,
S and P are identical to those of a run at κ = −0.06.

| Setting | Statistic | Level 0 | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- | --- | --- |
| ξ = 1 | Expected frequency | 0.881 [0.846, 0.912] | 0.887 [0.845, 0.908] | 0.891 [0.869, 0.952] | 0.903 [0.879, 0.956] |
| ξ = 1 | Expected severity | 0.916 [0.897, 0.950] | 0.886 [0.864, 0.901] | 0.912 [0.884, 0.938] | 0.921 [0.901, 0.944] |
| ξ = 1 | Expected pure premium | 0.811 [0.762, 0.851] | 0.786 [0.730, 0.812] | 0.818 [0.776, 0.880] | 0.836 [0.806, 0.890] |
| F | Expected frequency | 0.547 [0.523, 0.565] | 0.547 [0.531, 0.561] | 0.545 [0.535, 0.567] | 0.553 [0.540, 0.575] |
| S | Expected severity | 1.342 [1.314, 1.392] | 1.298 [1.265, 1.319] | 1.335 [1.294, 1.374] | 1.349 [1.319, 1.382] |
| P | Expected pure premium | 1.419 [1.333, 1.490] | 1.374 [1.276, 1.421] | 1.433 [1.358, 1.540] | 1.463 [1.410, 1.558] |

In log terms per year (the log of the ratio over 4; medians by level),
covariate drift alone lowers the expected frequency by 0.025–0.032 and the
expected severity by 0.020–0.030. Setting F lowers the frequency by
0.148–0.152: κ = −0.12 plus the covariate part. Setting S raises the
severity by 0.065–0.075, about $\iota = \operatorname{log1p}(0.10) \approx
0.095$ less the fall under covariate drift alone, and setting P raises the
pure premium by 0.080–0.095. The expected frequency of S and P equals that of
ξ = 1 alone, because their `concept_drift` is 0 and inflation does not change
λ. Under ξ = 1 the expected frequency falls from each start year to the next
in 20 of the 20 worlds at levels 0 and 1 and in 19 of the 20 at levels 2
and 3, and under F in every world and at every level; under S and P the
expected severity rises from each start year to the next in every world and
at every level. **These trends are properties of the generator's unsourced
rates (`frozen, no source`), not facts about real portfolios**; no number
here has been compared with a sourced trend.

### Thresholds of the tuning rules

| Threshold | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Smallest L3.2 gap (level-3 rule, step 2) | 0.01 | `TUNING_MIN_L32_GAP` in `benchmarks/score_table.py` | the Score gap of `PoissonGLMM()` over `PoissonGLM` without the hc columns that the level-3 weights must reach in each of the tuning worlds 0–19 | frozen, no source | no candidate source identified: a property of the protocol |
| Screen margin (drift rule, step 2) | 0.02 | `SCREEN_MARGIN` in `benchmarks/drift_table.py` | the margin that both proxies (the target's `Null` and the frozen-time oracle) must reach in every tuning world and at every level | frozen, no source | no candidate source identified: a property of the protocol |
| Confirmation (drift rule, step 3) | 4 sd of the paired difference | `CONFIRMATION_SDS` = 4.0 in `benchmarks/drift_table.py` | the margin that every fitted model must reach in each of the tuning worlds 0–19 | frozen, no source | no candidate source identified: a property of the protocol |

## v0.4: data defects and level 4

**Only the freMTPL2 aggregates below have a source; the constants set from
them are listed with them, and every other constant of this section has the
status `frozen, no source`.** By the owner's decision D-132, which extends D-091 to v0.4, the
freMTPL2 aggregates listed in D-132 are sources, cited below with the OpenML
id and the exact filter of each; every other new constant was provisional,
marked *(prov.)* in spec §13 and listed among the v0.4 open items of spec
§11, and is frozen for insbench 1.x by the owner's decision of 2026-12-17
(D-177; spec §14.12, row 59). None of them is calibrated, and replacing one
with a sourced value needs a new major version and a new suite, as for the
rest of this file. The constants are of four kinds:

- **freMTPL2 aggregates** (sourced) and the constants set from them: the
  sentinel value, the range of the `overlap` artefact and the level-4 values
  of `exposure_error_rate` and `duplicate_rate`, which as level-4 values have
  the status `frozen, no source`;
- **structural constants** of the observation layer (spec §13.4–§13.6):
  fixed in the code and the same in every task; no tuning rule changes them;
- **the level-4 preset** (D-139): every value `frozen, no source`. `missing_rate` and
  `error_rate` are tuned by the rule of spec §13.10 (D-140) on the tuning
  worlds `dgp_seed` 0–99 with `seed` 0 (its noise estimate uses `dgp_seed` 0
  with `seed` 1–20); the other values are fixed before the tuning. Like the
  presets of levels 0–3, they are properties of the benchmark, not
  statements about real portfolios. No acceptance world (`dgp_seed`
  1000–1019, 2000–2019 or 3000–3019) is used;
- **thresholds of the tuning rule**: properties of the protocol, not of
  portfolios.

Status values as in the v0.3 section; the qualifier **tuned** here means
chosen by the rule of D-140 on `dgp_seed` 0–99. Paths are relative to the
repository root. The defects change only the observed records (spec §13.1,
§13.8): the clean portfolio, the truth and the claims of a task with defects
are those of the same task with the defect knobs at 0, and every clean
statistic (the keys of `card.calibration["achieved"]` other than `observed`,
the tables of `benchmarks/realism.py`) describes them as at levels 0–3.

### freMTPL2 aggregates (sources, D-132)

**Source.** freMTPL2freq, the French motor third-party liability portfolio of
the R package [CASdatasets](https://github.com/dutangc/CASdatasets) (licence
GPL (≥ 2)), as published on OpenML as data set
[41214](https://api.openml.org/d/41214) (licence listed there: CC0). The
aggregates were computed locally on the OpenML copy with pandas during the
design of v0.4. Only these derived aggregates are cited; the data are not
downloaded into or committed to the repository (overview, invariant 5).

**Definitions.** `d` is the freMTPL2freq table with its twelve columns
`IDpol`, `ClaimNb`, `Exposure`, `Area`, `VehPower`, `VehAge`, `DrivAge`,
`BonusMalus`, `VehBrand`, `VehGas`, `Density` and `Region`, every row kept.
The *nine features* are the nine columns other than `IDpol`, `ClaimNb` and
`Exposure`. A *row with claims* has `ClaimNb` ≥ 1. Two rows are *exact twins*
if they agree in every column except `IDpol`. Each filter below is a pandas
expression on `d`; a reader who loads data set 41214 reproduces the value.

| Aggregate | Value | Filter | What it sets or checks |
| --- | --- | --- | --- |
| Share of rows with exposure above 1 | 0.181 % | `(d.Exposure > 1).mean()` | `exposure_error_rate` at level 4: the model's expected share of records with recorded exposure above 1 equals it (spec §13.5, D-138) |
| Mean excess of the rows with exposure above 1 | 0.114 years | `(d.Exposure[d.Exposure > 1] - 1).mean()` | the range 1..83 days of the `overlap` artefact (D-131); the model's mean excess, 0.1085 years at level 4, is a consistency check, not a target (spec §13.5) |
| Rows with claims that have a zero-claim twin | at most 1.37 % (0.0137) | over the rows with `ClaimNb` ≥ 1, the share for which a row with `ClaimNb` = 0 has the same nine features and the same `Exposure` | the bound of `duplicate_rate` for zero-claim copies (D-130, spec §13.7). A bound, because such a twin may be another policy with the same features |
| Exact twins, overall and by claim count (the duplicate shares of D-132) | 6.01 % of all rows (40 745 of 678 013) have an exact twin; 6.32 % of the rows with `ClaimNb` 0, 0.21 % of those with 1 and 0.00 % of those with ≥ 2. Equal rows need not be copies of one policy (D-155) | the share of rows that have an exact twin, `d.duplicated([*nine, "Exposure", "ClaimNb"], keep=False)` with `nine` the nine features, over all rows and over the rows with `ClaimNb` 0, 1 and ≥ 2 | the form of a duplicate: a zero-claim copy, not a copy that carries its claims (D-130); twins that match in every observed field are why a copy repeats its original's defects (spec §13.3) |
| Exact copies with their claims | a copy rate δ of about 0.001 at most (spec §11, D-130) | the exact-twin share is 0.21 % among the rows with one claim and 0.00 % among those with two or more, against 6.32 % among the rows without claims (row above); spec §11 and D-130 state the bound δ ≈ 0.001 without a further derivation | why a copy that carries its claims (the cross-validation leak trap) is only a stress option for a later stage (spec §11) |
| Sentinel spikes | `DrivAge` and `VehAge` show isolated spikes at 99 and 100 after a smooth tail (spec §13.4): `VehAge` 99 and 100 in 23 and 25 rows, `DrivAge` 99 and 100 in 70 and 3 rows | `(d.DrivAge == v).sum()` and `(d.VehAge == v).sum()` for `v` = 99 and 100, against the counts at the neighbouring values | the sentinel value 99 of `driver_age` and `vehicle_age` (spec §13.4, D-137); 99 alone is used |
| No out-of-range `BonusMalus` or `VehPower` | none (D-137) | `(~d.BonusMalus.between(50, 230)).sum()` and `(~d.VehPower.between(4, 15)).sum()`, the logical ranges of `bonus_malus` and `vehicle_power` | the validated-entry error forms: substitutions folded back into the range, no gross keying typos (D-137) |
| `BonusMalus` = 100 | 2.9 % of rows | `(d.BonusMalus == 100).mean()` | bears on the default 100 of `bonus_malus` (spec §13.4), which stays without a source (`frozen, no source`): a new driver and a record defaulted to the entry coefficient both show 100, so the share does not identify the defaulted records |
| Exposure by vehicle age | mean exposure 0.289 at vehicle age 0, 0.532 at 3–4 years and 0.618 at 21 years and more; full-year share 0.007 at vehicle age 0 against 0.38 at 21 years and more (spec §11) | with `e = d.Exposure.clip(upper=1)`: the mean of `e` and the share of `e == 1` over the rows with `VehAge` 0, with `VehAge` 3–4 and with `VehAge` ≥ 21 | the deferred cancellations (D-128, spec §11): the sign γ_V ≤ 0 of the recorded cancellation design and its inception alternative; no constant of v0.4 |

**Constants set from the aggregates.**

| Constant | Value | In the code | What it controls | Status | Source |
| --- | --- | --- | --- | --- | --- |
| Sentinel value | 99 for `driver_age` and `vehicle_age` | `ERROR_SENTINELS` in `insbench/corruption.py` | the value of the error form `sentinel`, outside the logical ranges (90 and 30) | sourced; in its value (the spikes, D-132, D-137); how often it occurs follows from `error_rate` and the equal form shares, both `frozen, no source` | freMTPL2 sentinel spikes (above) |
| Overlap range | $O$ uniform on 1..83 days | `MAX_OVERLAP_DAYS` = 83 and `overlap_days` in `insbench/corruption.py` | the days that an `overlap` artefact adds to the recorded period: mean 42 days = 0.1151 years for a full-year record; recorded days at most 448, recorded exposure at most 448/365 | sourced; set from a sourced aggregate (D-131, D-132): the mean overlap of a full-year record, 42 days = 0.1151 years, is close to freMTPL2's mean excess of 0.114 years; the model's mean excess above 1 is 0.1085 years at level 4, and 85.6 % of those records are full-year policies (spec §13.5) | freMTPL2 mean excess (above) |
| `exposure_error_rate` at level 4 | 0.0124 | `_LEVEL_4_KNOBS` in `insbench/config.py` | the probability that a policy's recorded exposure is an artefact. $\varepsilon^* = 2 \times 0.00181 / P_{>1}$ with $P_{>1} = 0.2919872$ at `full_year_share` 0.25, so $\varepsilon^* = 0.0123978$; the preset takes three significant digits, whose expected share of records above 1 is 0.18103 % (spec §13.5) | frozen, no source; derived exactly from the sourced share of exposure above 1 (D-138); a level-4 value (D-132, D-139), not changed by the tuning rule; a test recomputes $P_{>1}$ | freMTPL2 share of exposure above 1 (above) |
| `duplicate_rate` at level 4 | 0.01 | `_LEVEL_4_KNOBS` in `insbench/config.py` | the probability that a policy has one zero-claim copy; the copy flags do not depend on the claims, so about 1 % of the policies with claims have a copy, and a model fitted on every record underestimates the frequency level by a factor of about $1/(1 + \delta)$ (spec §13.7) | frozen, no source (D-139); chosen below the sourced bound of 1.37 %, not matched to it | freMTPL2 zero-claim twins (above) |

What is matched and what is not: the expected share of records with recorded
exposure above 1 equals freMTPL2's share at level 4 up to the rounding of
$\varepsilon$ (0.18103 % against 0.181 %); the mean excess
of those records (0.1085 against 0.114 years) is a consistency check; the
excess exposure mass is not matched. `full_term`, which has no source,
carries most of the recorded excess exposure: at `full_year_share` 0.25 the
expected excess is $101.85\,\varepsilon$ days per policy against a mean term
of 203.31 days, so the recorded total exposure is inflated by about
$0.501\,\varepsilon$ (relative; spec §13.5, §11). `duplicate_rate` stays
below the zero-claim bound without being matched to it, and `missing_rate`,
`error_rate` and `missing_mechanism` have no source.

### Missing values

Spec §13.6 (D-136). Missingness comes by source block: the present columns
of a block are missing together, and the anchors `driver_age` and `region`
are never missing.

| Constant | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Source blocks and anchors | `licence` (`licence_years`), `history` (`bonus_malus`), `vehicle` (`vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `vehicle_model`), `location` (`density`, `area`, `postcode`), `auxiliary` (every `aux_*`); anchors `driver_age` and `region` | `BLOCKS`, `BLOCK_COLUMNS` and `ANCHORS` in `insbench/missingness.py` | which columns go missing together, and which never do | frozen, no source (D-132, D-136) | no candidate source identified |
| The `history` block | kept | `BLOCKS` in `insbench/missingness.py` | whether a bonus-malus can be missing at all; a missing claims history also appears as the error default 100 (spec §13.4) | frozen, no source (D-136); kept by the freeze (D-177; spec §14.12, row 62) | no candidate source identified |
| Equal block rates | every block at `missing_rate` $p$ | `missing_probabilities` in `insbench/missingness.py` ($\pi_{ib} = p\,\psi_b(i)$ for every block) | each eligible column is missing with probability exactly $p$ on average over the canonical population (at `covariate_drift` 0) | frozen, no source (D-132); no block multipliers (spec §11; frozen by D-177, spec §14.12, row 59) | no candidate source identified: no source gives relative missing rates of motor rating fields (spec §13.6) |
| MAR weights | 1/3 for each of the three terms | `_MAR_TERMS` = 3.0 in `insbench/missingness.py` | $\psi = 1 + (r_\text{age} + r_\text{reg} + s_\text{start})/3$ under `"MAR"`, the same for every block; $\psi \in (0, 2)$ | frozen, no source (D-132) | no candidate source identified |
| MAR directions | older drivers, rural regions (the order of decreasing median density) and earlier start days miss more | `_tilts`, `MAR_REGION_ORDER` and `_start_term` in `insbench/missingness.py` | the sign of each MAR term; under `"MAR"` the out-of-time test part (the latest cohort) has fewer gaps than its training part | frozen, no source (D-132) | no candidate source identified |
| MNAR strength $\kappa_\text{M}$ | 0.8 | `MNAR_WEIGHT` in `insbench/missingness.py` | $\psi = 1 + \kappa_\text{M}\sigma_b r_b$ under `"MNAR"`, in $(0.2, 1.8)$ | frozen, no source (D-132) | no candidate source identified |
| MNAR drivers and directions $\sigma_b$ | `licence`: `licence_years`, −1; `history`: `bonus_malus`, +1; `vehicle`: `vehicle_age`, −1; `location`: `area`, −1; `auxiliary`: none ($\psi = 1$) | `MNAR_DRIVERS` and `MNAR_DIRECTIONS` in `insbench/missingness.py` | which clean values miss more: novice licences, a malus, new vehicles and rural addresses; a missing licence, record or vehicle signals higher risk, a missing location lower risk | frozen, no source (D-132) | no candidate source identified |

The missing rates are exact in expectation only at `covariate_drift` 0. Under
drift the drivers move with the cohort while the mid-rank tables stay those
of the canonical population; a design probe (level 2, 300 000 policies,
$p = 0.05$) gave relative changes of the block rates of at most +3.4 % (MAR)
and −6 % (MNAR) at $\xi = 1$, about half that at $\xi = 0.5$, the level-4
value (spec §13.6). The card reports the achieved shares
(`calibration["achieved"]["observed"]["missing"]`).

### Input errors

Spec §13.4 (D-137): a validated entry system. Values stay in their logical
range except the two sentinels (above) and the density unit error, and
labels stay in their category lists.

| Constant | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Equal shares of the error forms | $1/\lvert\mathcal F_c\rvert$ for each form of column $c$ | `form_index` and `ERROR_FORMS` in `insbench/corruption.py` | which form a selected cell takes: `driver_age` substitution or sentinel (1/2 each), `bonus_malus` substitution or default (1/2 each), `vehicle_age` substitution, default or sentinel (1/3 each); the other columns have one form | frozen, no source (D-132, D-137) | no candidate source identified |
| Directions of a wrong level | the previous or the next label of the category list, 1/2 each | `shift_level` in `insbench/corruption.py` | the label a categorical error writes (cyclically); for `fuel` uniform over the two other levels | frozen, no source (D-132) | no candidate source identified |
| Default of `bonus_malus` | 100 | `ERROR_DEFAULTS` in `insbench/corruption.py` | the value of the form `default`: the entry coefficient of the French scale (CRM 1.00), assigned when the previous insurer's record is missing; in range, so not detectable row by row | frozen, no source (D-132) | no candidate source identified for the share of defaulted records; freMTPL2's `BonusMalus` = 100 share (above) counts new drivers and defaulted records together |
| Default of `vehicle_age` | 0 | `ERROR_DEFAULTS` in `insbench/corruption.py` | the value of the form `default`: a missing first-registration date defaulted to the policy year | frozen, no source (D-132) | no candidate source identified |
| Density unit factor | 100 | `DENSITY_DIVISOR` = 100.0 in `insbench/corruption.py` | the form `unit`: people per hectare instead of per km², observed values in [0.01, 300] | frozen, no source (D-132) | no candidate source identified |

### Exposure artefacts

Spec §13.5 (D-131, D-138). Artefacts only enlarge the recorded exposure; the
clean exposure, the claims and the truth keep the clean period.

| Constant | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Equal shares of the two forms | 1/2 each | `form_index` and `EXPOSURE_FORMS` in `insbench/corruption.py` | whether an artefact is `full_term` or `overlap` | frozen, no source (D-132, D-138) | no candidate source identified |
| The form `full_term` | recorded days 365 | `EXPOSURE_FORMS` and `recorded_days` in `insbench/corruption.py` | a short period recorded with the annual term; a no-op on a full-year policy; it carries most of the recorded excess exposure (above) | frozen, no source (spec §13.5; spec §14.12, row 57) | no candidate source identified |

### Level 4: the preset

Spec §13.10 (D-139). Level 4 is the level-3 preset plus a heavy severity
tail, moderate drift and data defects. Every value has the status `frozen,
no source` (D-132, extending D-091; D-177). The tuning rule (D-140) changes only `missing_rate` and
`error_rate`, and only raises them; every other value is fixed before the
tuning.

| Knob | Level 4 | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| frequency, portfolio and hc knobs (`target_freq` … `postcode_weight`) | level 3's values (spec §12.7) | `_LEVEL_4_KNOBS` in `insbench/config.py` | as at level 3 | as in the tables above and the v0.3 section (the hc weights tuned for level 3, D-098) | as for level 3 |
| severity knobs (`target_sev`, `sev_signal_strength`, `severity_family`, `freq_sev_dependence`) | level 3's values: 2000, 0.3, gamma, 0 | `_LEVEL_4_KNOBS` in `insbench/config.py` | as at level 3 | frozen, no source (portfolio-level table above) | see "Candidate sources: Severity" |
| `tail_prob` | 0.05 | `_LEVEL_4_KNOBS` in `insbench/config.py` | the probability of the Pareto tail: the setting of the v0.2 acceptance (spec §10.10) | frozen, no source (D-139) | see "Candidate sources: Severity" |
| `tail_alpha` | 2.5 | `_LEVEL_4_KNOBS` in `insbench/config.py` | the Pareto index: finite variance; $\alpha \le 2$ makes severity Scores unstable (spec §11) | frozen, no source (D-139) | see "Candidate sources: Severity" |
| `covariate_drift` | 0.5 | `_LEVEL_4_KNOBS` in `insbench/config.py` | half the stress setting F of spec §12.12; the transports of the v0.3 table "Calendar time and drift" at half their rates | frozen, no source (D-139) | as for the transports (v0.3 section) |
| `concept_drift` | 0.25 | `_LEVEL_4_KNOBS` in `insbench/config.py` | a level trend $\kappa\zeta = -0.03$ per year, with $\kappa = -0.12$ (D-125) | frozen, no source (D-139) | motor claim frequency by year (v0.3 candidate sources) |
| `inflation` | 0.03 | `_LEVEL_4_KNOBS` in `insbench/config.py` | claims inflation of 3 % a year | frozen, no source (D-139) | price indices for claims inflation (v0.3 candidate sources) |
| `missing_rate` | 0.10 (candidate 7, at the cap) | `_LEVEL_4_KNOBS` in `insbench/config.py` | $p$, per eligible cell: the expected missing share of every eligible column | frozen, no source; tuned (D-140): the first candidate of `missing_rate`$_j = \min(0.03 + 0.01j,\ 0.10)$ that passes the screen and is confirmed | no candidate source identified |
| `missing_mechanism` | `"MNAR"` | `_LEVEL_4_KNOBS` in `insbench/config.py` | missingness that depends on the block's own clean value (above) | frozen, no source (D-139) | no candidate source identified |
| `error_rate` | 0.045 (candidate 7) | `_LEVEL_4_KNOBS` in `insbench/config.py` | $\rho$, per eligible cell: the probability that a cell is selected for an input error | frozen, no source; tuned (D-140): `error_rate`$_j = \min(0.01 + 0.005j,\ 0.05)$ of the same candidate $j$ | no candidate source identified |
| `duplicate_rate` | 0.01 | `_LEVEL_4_KNOBS` in `insbench/config.py` | see "Constants set from the aggregates" | frozen, no source (D-139); below the sourced bound | freMTPL2 zero-claim twins (above) |
| `exposure_error_rate` | 0.0124 | `_LEVEL_4_KNOBS` in `insbench/config.py` | see "Constants set from the aggregates" | frozen, no source (D-139); derived exactly from the sourced share of exposure above 1 (D-138) | freMTPL2 share of exposure above 1 (above) |

`benchmarks/level4_tuning.py` refuses to tune a preset whose fixed values
differ from these (`FIXED_KNOBS`, checked against level 3's knobs).

### Thresholds of the level-4 tuning rule

Spec §13.10 (D-140), fixed before any run.

| Threshold | Value | In the code | What it controls | Status | Candidate sources |
| --- | --- | --- | --- | --- | --- |
| Candidate steps and caps | `missing_rate` from 0.03 in steps of 0.01 up to 0.10; `error_rate` from 0.01 in steps of 0.005 up to 0.05; candidates $j$ = 0, …, 8 as decimal literals | `MISSING_START`, `MISSING_STEP`, `MISSING_CAP`, `ERROR_START`, `ERROR_STEP`, `ERROR_CAP` and `CANDIDATE_LITERALS` in `benchmarks/level4_tuning.py` | the rates that the rule tries, in order; if candidate 8 (0.10, 0.05) fails, the owner is asked and the criterion is not relaxed | frozen, no source (D-140) | no candidate source identified: a property of the protocol |
| Screen band (step 1) | ±20 % (relative) | `SCREEN_BAND` = 0.20 in `benchmarks/level4_tuning.py` | how far each realised defect share (missing cells, selected error cells, copies, selected artefacts) may lie from its rate in each of the tuning worlds 0–99 | frozen, no source (D-140) | no candidate source identified: a property of the protocol |
| Confirmation (step 2) | 4 sd of the drop | `CONFIRMATION_SDS` = 4.0 in `benchmarks/level4_tuning.py` | the drop Score(clean) − Score(observed) that every L4.2 model must reach in each of the tuning worlds 0–19, with the sd (ddof 1) over `dgp_seed` 0 and `seed` 1–20; the D-107 rule | frozen, no source (D-140) | no candidate source identified: a property of the protocol |

No input of the observation layer depends on `dgp_seed` (spec §13.2,
§13.3), and every screen world has `seed` 0. So the four realised defect
shares of the screen are the same in the 100 worlds, and the band is in
effect checked on one draw per candidate.

### Level 4: tuning record and achieved statistics

**Tuning record.** The tuning rule of spec §13.10 (D-140) records in D-139
and D-140 the chosen rates, the screen minima per criterion over the 100
worlds, the sd of the drop of each L4.2 model, the smallest ratio of drop to
sd per model, the warnings and the runtime. Result of 2026-12-16: candidate 7,
`missing_rate` 0.10 and `error_rate` 0.045, the first confirmed; the numbers
are in D-140 and in the "Tuning result" of spec §13.10.

**Achieved statistics.** Produced by `benchmarks/realism.py` at level 4 on
the tuning worlds `dgp_seed` 0–19 with `seed` = `dgp_seed`, 200,000
policies, the severity setting `default` (no override, so level 4's own tail)
(`python benchmarks/realism.py run realism4.jsonl --levels 4 --settings
default --first 0 --last 19 --workers 1`), with insbench 0.3.0.dev0 (the
v0.4 development branch, before the version bump), numpy 2.5.3 and the
provisional preset of D-139 before the tuning. Cells are the median over the
20 worlds with the minimum and maximum in brackets; the tables copy rows of
`realism.py summary`. The run took 52 s of wall time in one process (a
median 2.60 s per task for generation and description), on a laptop that was
running the level-4 tuning at the same time. `realism.py` refuses the
acceptance worlds 3000–3019.

The first table describes the clean policies (`task.clean_data(task.data)`,
the data of the same task without defects). They do not depend on
`missing_rate` or `error_rate` (spec §13.1), so the tuning leaves them
unchanged. The targets hold on the reference sample at the start of the
calendar window (spec §11, §12.8). The portfolio's period truths include
level 4's covariate drift, concept drift and inflation over the start years
2021–2025, so its expected frequency lies below 0.10 and its expected
severity above 2,000.

| Statistic | Target | Level 4 |
| --- | ---: | ---: |
| Claims |  | 9,944 [9,624, 10,064] |
| Claim frequency ΣN / Σe | 0.1000 | 0.0893 [0.0864, 0.0904] |
| Expected frequency Σeλ / Σe | 0.1000 | 0.0886 [0.0879, 0.0892] |
| Share of policies with ≥ 1 claim |  | 4.65 % [4.51 %, 4.70 %] |
| Mean exposure Σe / n (years) | 0.5570 | 0.5569 [0.5557, 0.5583] |
| Share of full-year policies | 25.00 % | 24.99 % [24.87 %, 25.17 %] |
| Observed severity ΣS / ΣN | 2,000 | 2,135 [2,094, 2,200] |
| Expected severity Σeλ·mu_true / Σeλ | 2,000 | 2,125 [2,112, 2,143] |
| Observed / expected severity |  | 1.007 [0.987, 1.031] |
| Median claim amount |  | 1,310 [1,269, 1,361] |
| 75 % quantile |  | 2,722 [2,663, 2,783] |
| 90 % quantile |  | 4,792 [4,646, 4,882] |
| 95 % quantile |  | 6,590 [6,415, 6,834] |
| 99 % quantile |  | 12,732 [12,198, 13,645] |
| 99.9 % quantile |  | 30,876 [23,175, 39,575] |
| CV of claim amounts |  | 1.43 [1.23, 3.00] |
| Share of total from largest 1 % of claims |  | 9.80 % [8.53 %, 11.99 %] |
| Share of total from largest 0.1 % of claims |  | 2.39 % [1.61 %, 4.87 %] |
| Largest claim share |  | 0.47 % [0.19 %, 2.72 %] |
| Observed pure premium ΣS / Σe | 200.0 | 190.7 [181.2, 197.9] |
| Expected pure premium Σe·pp_true / Σe | 200.0 | 188.4 [185.7, 190.6] |
| Observed / expected pure premium |  | 1.014 [0.972, 1.051] |
| sd of log λ | 0.600 | 0.594 [0.581, 0.613] |
| sd of log mu_true | 0.300 | 0.299 [0.290, 0.305] |
| sd of log pp_true |  | 0.771 [0.727, 0.802] |
| corr(log λ, log mu_true) |  | 0.432 [0.254, 0.509] |
| Oracle Gini, frequency |  | 0.340 [0.327, 0.363] |
| Oracle Gini, severity |  | 0.191 [0.179, 0.206] |
| Oracle Gini, pure premium |  | 0.457 [0.430, 0.487] |
| corr(N, S/N) |  | 0.027 [0.007, 0.045] |
| corr(N, S/(N·mu_true)) |  | 0.000 [−0.009, 0.013] |
| Obs./exp. severity, N ≥ 2 vs N = 1 |  | 1.009 [0.934, 1.076] |

The second table describes the defects of the observed records, next to the
knob or the model's expectation and, where D-132 gives one, the freMTPL2
aggregate. Copies and exposure artefacts depend only on `duplicate_rate` and
`exposure_error_rate`, which the tuning does not change. The rows of missing
values and input errors depend on the tuned `missing_rate` and `error_rate`;
they come from a second run of the same command on the same worlds at the
tuned preset (insbench 0.3.0.dev0, 4 processes, 46 s), whose other rows are
identical to the first run's. The share of changed cells lies below
`error_rate` because a selected cell can keep its value (a no-op, spec
§13.4) and missing cells do not count.

| Defect | Knob / expectation | freMTPL2 | Level 4 |
| --- | ---: | ---: | ---: |
| Records (policies and copies) |  |  | 201,993 [201,927, 202,072] |
| Copies per policy | 1.00 % |  | 1.00 % [0.96 %, 1.04 %] |
| Policies with claims that have a zero-claim copy | 1.00 % | ≤ 1.37 % | 1.01 % [0.85 %, 1.18 %] |
| Missing cells (eligible columns) | 10.00 % |  | 9.89 % [9.84 %, 9.96 %] |
| Records with a missing value |  |  | 40.38 % [40.17 %, 40.52 %] |
| Cells changed by an input error | 4.50 % |  | 4.13 % [4.10 %, 4.16 %] |
| Broken consistency rules (records) |  |  | 27,830 [27,531, 28,096] |
| Records with recorded exposure > 1 | 0.181 % | 0.181 % | 0.184 % [0.170 %, 0.200 %] |
| Mean excess above 1 year (years) | 0.1085 | 0.114 | 0.1095 [0.1046, 0.1163] |
| Recorded frequency ΣN / Σ recorded e |  |  | 0.0879 [0.0850, 0.0890] |
| Recorded / clean total exposure (copies included) |  |  | 1.0163 [1.0159, 1.0167] |

The share of records above 1 and their mean excess scatter around the
model's expectations (0.181 % and 0.1085 years), which are matched to and
checked against freMTPL2 by construction (above); they are not independent
evidence of realism. The recorded total exposure exceeds the clean one by
about 1.6 %: the copies add about 1 % and the artefacts about
$0.501\,\varepsilon$, mostly through `full_term`. A model that uses the
recorded exposure without removing the copies therefore sees a recorded
frequency below the clean one.

## Candidate sources (not yet used)

The freeze of 2026-12-17 declined further calibration for insbench 1.x
(D-177): a value taken from one of these sources would change generated data,
so it can enter only with a new major version and a new suite. The list is
kept for that case.

- freMTPL2freq ([OpenML 41214](https://api.openml.org/d/41214),
  [CASdatasets](https://github.com/dutangc/CASdatasets)): aggregates computed
  locally, e.g. the claim frequency, exposure distribution and marginal feature
  distributions. The dataset itself must not be committed (overview,
  "Forbidden"). Its license terms for derived aggregates should be confirmed
  first. For the aggregates listed in D-132 the owner has decided (OpenML
  lists CC0, the CASdatasets original is GPL (≥ 2)): they are cited as
  sources in "freMTPL2 aggregates (sources, D-132)" (v0.4 section).
- Published portfolio statistics from insurers' associations or regulators,
  cited with URL and access date.

### Severity

Nothing below is used yet, and no number from these sources has been
adopted; choosing a sourced severity target needs the owner's decision and,
from v1.0, a new major version and a new suite (D-177). Row-level data is not downloaded
into or committed to the repository.

- freMTPL2sev ([OpenML 41215](https://api.openml.org/d/41215),
  [CASdatasets](https://github.com/dutangc/CASdatasets)): the individual
  claim amounts of the freMTPL2freq policies (French motor third-party
  liability), linked by policy id. Aggregates that could be computed
  locally: the mean, median and quantiles of the claim amount, its CV, the
  share of the total amount from the largest 1 % and 0.1 % of claims, the
  mean amount by number of claims of a policy (the dependence that
  `freq_sev_dependence` models), and the severity relativities by feature
  next to the frequency relativities, which would show whether frequency
  and severity relativities are as strongly aligned as in the generator.
  The license terms for derived aggregates should be confirmed first, as
  for freMTPL2freq.
- Other open motor datasets with claim amounts (for example in
  CASdatasets), for the same aggregates in another market.
- Published motor claim statistics of insurers' associations, regulators or
  statistical offices: average claim cost by year and cover (third-party
  property damage, bodily injury, own damage), and where published the share
  of large claims in the total amount, cited with URL and access date.

A claim-size statistic is comparable with the generator only when its
currency and year (claims inflation), cover, deductibles and limits, and
development state (paid, incurred or ultimate; open claims) are stated. The
generator's amounts are ultimate amounts of single claims in unspecified
currency units, without deductibles, limits or reporting delay, and
`target_sev` sets only their scale.

### Vehicle models, postcodes and time (v0.3)

Nothing below is used yet, and no number from these sources has been
adopted; replacing a constant of the section "v0.3: vehicle models, postcodes
and calendar time" with a sourced value needs the owner's decision and, from
v1.0, a new major version and a new suite (D-177). Row-level
data is not downloaded into or committed to the repository, and published
figures are cited with URL and access date.

- **freMTPL2freq** (above) has the brand (`VehBrand`) and the region
  (`Region`) but neither the vehicle model nor a postal code. Its aggregates
  could give the spread of the frequency relativities between brands and
  between regions: a scale against which to judge the effects within the
  brand and within the region (`vehicle_model_weight`, `postcode_weight`),
  not those effects themselves.
- **Vehicle-registration statistics by make and model** of registration
  authorities (for example the UK Department for Transport's vehicle
  licensing statistics and the German Kraftfahrt-Bundesamt): the number of
  models per make and the popularity of the models within a make (the
  allocation, the Zipf exponent, `n_vehicle_models`), and the fleet by age
  and fuel type over the years (the vehicle-age and fuel rates of covariate
  drift).
- **Rating classes of vehicle models and regions.** In Germany the GDV
  publishes type classes (Typklassen) per car model and regional classes
  (Regionalklassen) per registration district, recalculated every year from
  the claims of the market; in the UK cars are rated in insurance groups.
  The spread of the classes within a make, or of the districts within a
  federal state, could bound `vehicle_model_weight` and `postcode_weight`.
  They are classes, not relativities: turning them into a spread of log
  relativities needs the definition of the classes, and a district is much
  larger than a postcode.
- **Open motor data with a postal code:** `beMTPL97` in
  [CASdatasets](https://github.com/dutangc/CASdatasets), a Belgian motor
  third-party liability portfolio with the postal code of the policyholder.
  With public boundary files of the postal codes, the spatial structure of
  the frequency (range, smoothness, unstructured share) could be estimated
  locally, as for freMTPL2. Its variables and its license terms for derived
  aggregates should be confirmed first.
- **Spatial claim-frequency models in the actuarial literature**, which fit
  an effect of the region or postal code next to the other rating factors,
  for example Denuit and Lang (2004), Gschlößl and Czado (2007) and
  Henckaerts et al. (2018). Refitted to open data with postal codes, such a
  model would give the size, range and smoothness of a spatial effect and its
  unstructured part (the covariance family, the nugget, `spatial_range`,
  `postcode_weight`).
- **Census population by postal code or municipality** (national statistical
  offices; Eurostat's GEOSTAT population grid): how unequal the postcodes of
  a region are (the size tilt), the number of postal codes of a country
  (`n_postcodes`), and the spread of the log density within a postal code
  (the copula correlation).
- **Fleet statistics:** ACEA's reports on the vehicles in use in the EU and
  Eurostat's road-transport statistics of passenger cars by age and fuel
  type, for the rates of vehicle age and fuel.
- **Population and licence-holder statistics by age** (statistical offices,
  licensing authorities), for the rate of driver age; population density by
  year, for the density shift.
- **Motor claim frequency and average claim cost by year** from insurers'
  associations and regulators (for example the GDV's yearly motor
  statistics), for κ and for comparison with the trends by start year above.
- **Price indices** for claims inflation ($r_S$, $r_P$): the sub-indices of
  Eurostat's harmonised index of consumer prices for the maintenance and
  repair of vehicles and for spare parts, and the corresponding items of the
  US consumer price index of the Bureau of Labor Statistics. Bodily-injury
  costs follow other indices (wages, medical costs), which the generator's
  single rate does not separate.

A trend is comparable with the generator only when its cover, period and
price basis are stated and when it is a trend by underwriting cohort: the
trends above are by start year of the policy, with period-average truths
(D-086), while published statistics are often by accident or calendar year.
