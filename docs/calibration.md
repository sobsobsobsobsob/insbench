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
| Share of policies with ≥ 1 claim | none (generated portfolios: 5.25, 4.99 and 5.10 % at levels 0, 1 and 2 for `dgp_seed` 0, `seed` 0; medians 5.13–5.26 % by level, range 4.99–5.36 %, over `dgp_seed` 0–19 with `seed` = `dgp_seed`; see the two tables below) | needs source | — | — |
| Mean exposure | 0.5570 years (exact, at `full_year_share` 0.25; spec §4.5) | provisional | — | — |
| Share of full-year policies | 0.25 (knob `full_year_share`) | provisional | — | — |
| sd of log λ | 0.6 at every level (knob `signal_strength`) | provisional | — | — |
| Frailty variance | 0.1 at level 0, 0.3 at levels 1 and 2 (knob `frailty_var`) | provisional | — | — |
| Mean severity (claim-weighted mean of `mu_true` on R; ΣS / ΣN in a portfolio) | 2 000 currency units (knob `target_sev`, all levels); chosen by the owner on 2026-12-12 without a source (D-064) | provisional | — | — |
| Pure premium (exposure-weighted mean of `pp_true` on R) | 200 per year, implied by `target_freq` × `target_sev` (not a knob) | provisional | — | — |
| sd of log `mu_true` | 0.3 at every level (knob `sev_signal_strength`) | provisional | — | — |
| Claim-size body | gamma (knob `severity_family`) with shape κ = 1 (`GAMMA_SHAPE`, an exponential body); the lognormal alternative has σ = √log 2 ≈ 0.8326 (`LOGNORMAL_SIGMA`); both have mean 1 and coefficient of variation 1 (D-066) | provisional | — | — |
| Probability of the Pareto tail | 0, no tail (knob `tail_prob`) | provisional | — | — |
| Pareto index | 2.5 (knob `tail_alpha`; used only when `tail_prob` > 0) | provisional | — | — |
| Frequency–severity dependence ρ | 0 (knob `freq_sev_dependence`) | provisional | — | — |
| Claim-amount quantiles, CV and share of the largest claims | none (generated portfolios: see "Severity: achieved statistics of generated portfolios") | needs source | — | — |
| Correlation of log λ and log `mu_true` over policies | none (generated portfolios: medians 0.54–0.73 by level, range 0.35–0.88; see below) | needs source | — | — |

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

## Severity: achieved statistics of generated portfolios

**These are properties of the generator, not facts about real portfolios.**
No number in this section has been compared with a sourced aggregate, and
none is a calibration target. They show what the provisional severity
settings of the table above produce, so that the owner and reviewers can
judge them against published figures once there are any.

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

## Candidate sources (not yet used)

- freMTPL2freq ([OpenML 41214](https://api.openml.org/d/41214),
  [CASdatasets](https://github.com/dutangc/CASdatasets)): aggregates computed
  locally, e.g. the claim frequency, exposure distribution and marginal feature
  distributions. The dataset itself must not be committed (overview,
  "Forbidden"). Its license terms for derived aggregates should be confirmed
  first.
- Published portfolio statistics from insurers' associations or regulators,
  cited with URL and access date.

### Severity

Nothing below is used yet, and no number from these sources has been
adopted; choosing a sourced severity target needs the owner's decision.
Row-level data is not downloaded into or committed to the repository.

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
