# insbench specification: data generating process and evaluation

Status: **v0.0 draft, the specification for v0.1.** Requirements come from
[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md); deviations and their reasons are in
[decisions.md](decisions.md) (cited as D-0xx). Numbers marked *(prov.)* are
provisional starting points: preset values are tuned in v0.1 within the
acceptance criteria and recorded in the decision log; feature-distribution
targets are calibrated against aggregates listed in
[calibration.md](calibration.md).

Severity (v0.2), high-cardinality features and time (v0.3) and data defects
(v0.4) are out of scope here except for §10.

## 1. Notation

| Symbol | Meaning |
| --- | --- |
| $i = 1..n$ | policy index, `n_policies` |
| $x_i$ | features of policy $i$ |
| $e_i \in (0, 1]$ | exposure in years |
| $N_i$ | claim count |
| $\lambda_i$ | true expected annual claim frequency given $x_i$ (the oracle) |
| $\Theta_i$ | unobserved heterogeneity (frailty), mean 1, variance $\varphi$ = `frailty_var` |
| $s$ | `signal_strength`: standard deviation of $\log\lambda$ on the reference sample |
| $w = (w_\text{lin}, w_\text{nonlin}, w_\text{inter})$ | variance shares of the components |
| $R$ | reference sample, $n_R = 200\,000$ policies drawn from the world |
| $\operatorname{mean}_R$, $\operatorname{sd}_R$ | mean and population standard deviation (ddof = 0) over $R$ |
| $t_j(x)$ | fixed transform of numeric feature $j$ (§5.1) |

## 2. Randomness

All randomness comes from named streams in `insbench.rng` (D-008):

```text
SeedSequence(entropy=seed, spawn_key=(domain, crc32(root), crc32(sub), ...))
bit generator: PCG64DXSM
```

- **World streams** (`domain = 0`) are fed by `dgp_seed`; **sample streams**
  (`domain = 1`) by `seed`. Seeds are integers in $[0, 2^{128})$.
- Roots are registered in `insbench.rng.STREAMS` (append-only). Sub-names are
  free-form identifiers.
- Every quantity that may grow later gets its own sub-stream, so growth never
  shifts existing draws: one stream per feature, per noise column, per
  interaction term.
- Selections are prefix-stable: interaction terms are taken as the first
  `n_interactions` entries of a world-specific permutation of the whitelist, so
  raising `n_interactions` keeps the existing terms.
- Integer and categorical columns are produced by integer primitives
  (`integers`, `poisson`, `binomial`), by comparing uniforms with probability
  tables (inverse CDF), or by integer arithmetic. They are never produced by
  rounding the result of a transcendental function at a point where an exact
  tie is plausible. IEEE basic operations (+, −, ×, ÷, `floor` of their result)
  are identical on every platform; `exp`, `log` and `pow` may differ in the
  last bit.

Stream map for v0.1:

| Stream | Domain | Used for |
| --- | --- | --- |
| `ref/<feature>`, `ref/exposure` | world | reference sample |
| `lin/<feature>` | world | linear coefficients and level effects |
| `nonlin/<feature>`, `nonlin/steps_<feature>` | world | knots, spline coefficients, shape weights, step functions |
| `inter/pairs`, `inter/triples` | world | permutations of the whitelists |
| `inter/term_<kk>` | world | term weight and categorical scores of term `kk` |
| `features/<feature>`, `features/aux_<jj>` | sample | portfolio features, noise features |
| `exposure/full`, `exposure/partial` | sample | exposure |
| `frailty` | sample | $\Theta$ |
| `claims` | sample | $N$ |
| `split/<kind>` | sample | train/test split |

## 3. Pipeline

```text
knobs + overrides ──validate──▶ world (dgp_seed) ──▶ portfolio (seed) ──▶ truth ──▶ claims (seed) ──▶ task ──▶ report
                                 │                       features, exposure     λ        Θ, N          split    metrics vs λ
                                 └ reference sample R, coefficients, functions, normalisation, β₀
```

The world depends on `dgp_seed` and the knobs only, not on `seed` or
`n_policies`. The truth is a deterministic function of the world and the
features. Models see train and test data without the truth; `metrics` compares
their predictions with λ.

## 4. Features and exposure (v0.1)

The DAG and its parameters are the same in every world (D-020).
`dependence_strength` $d$ (default 1) multiplies every coupling term below;
$d = 0$ removes the coupling, $d > 1$ strengthens it. Logical constraints
(licence ≤ age − 18, area derived from density) are not affected by $d$.

| Column | dtype | Definition *(all parameters prov.)* |
| --- | --- | --- |
| `driver_age` $A$ | int64 | $A = \min(90,\ 18 + \lfloor 73 B \rfloor)$, $B \sim \text{Beta}(2.0, 3.2)$ |
| `licence_years` $L$ | int64 | $L = \max(0,\ A - 18 - \lfloor E \rfloor)$, $E \sim \text{Exp}(\text{mean } 3)$ (years between 18th birthday and licence) |
| `bonus_malus` | int64 | see §4.1 |
| `vehicle_age` $V$ | int64 | $V = \min(30, \lfloor G \rfloor)$, $G \sim \text{Gamma}(1.6,\ \text{scale } 4.5)$ |
| `vehicle_power` $P$ | int64 | $P = 4 + \text{Binomial}(11, p)$, $\operatorname{logit} p = \operatorname{logit} 0.22 + 0.25\, d\,(A - 45)/14$ |
| `vehicle_brand` | categorical, `B01`–`B12` | multinomial logit, §4.2 |
| `fuel` | categorical, `petrol`, `diesel`, `hybrid` | multinomial logit relative to petrol: diesel $0.1 + 0.04\,d\,(V-7)$, hybrid $-2.0 - 0.30\,d\,(V-3)$ |
| `region` | categorical, `R01`–`R20` | $\Pr(r) \propto r^{-0.8}$ |
| `density` $D$ | float64 | $\log D = \bar m + d\,(m_r - \bar m) + 1.1 Z$, clipped to $[1, 30\,000]$; $m_r$ in §4.3 |
| `area` | ordered categorical `A`–`F` | from $D$: A < 50 ≤ B < 200 ≤ C < 500 ≤ D < 2000 ≤ E < 10 000 ≤ F |
| `aux_01`… | float64 | noise features, §4.4 |
| exposure $e$ | float64 | §4.5 |

Columns of `X` in this order; noise features last. Categorical columns use
fixed category lists; the first category is the reference level in one-hot
designs.

Simulated with these parameters (400 000 draws, $d = 1$): driver age mean
45.6, sd 14.3; licence years mean 25.1, corr(age, licence) 0.98; bonus-malus
at 50 for 64 %, 90th percentile 76; vehicle age mean 6.7; power mean 6.5;
density median 264 (5–95 %: 16–4 600); area shares A–F 19/26/18/24/12/1 %;
exposure mean 0.56 with 25 % full years.

### 4.1 Bonus-malus (integer arithmetic)

A table $T[l, k]$ for $l \in 0..72$, $k \in 0..8$: start at 100; apply
$b \leftarrow \max(50, \lfloor 95 b / 100 \rfloor)$ $\min(l, 13)$ times
(claim-free years), then $b \leftarrow \min(230, \lfloor 125 b / 100 \rfloor)$
$k$ times (recent penalised claims).

`bonus_malus` $= T[\lfloor d L \rfloor, K]$ with
$K = \min(8, \text{Poisson}(0.20 + 0.15\, d\, \mathbb 1[L < 3]))$.

### 4.2 Vehicle brand

$\Pr(b \mid P) \propto \pi_b \exp\{d\, \alpha_b (P - 6.4)/2\}$ with

| | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B09 | B10 | B11 | B12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\pi_b \propto$ | 12 | 10 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 3 | 2 | 1 |
| $\alpha_b$ | −0.6 | −0.4 | −0.3 | −0.2 | −0.1 | 0 | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 |

Sampled by inverse CDF: one uniform per policy compared with the row-wise
cumulative probabilities.

### 4.3 Region medians of density

$m_r = \log(\text{median}_r)$ with medians (people/km², R01…R20):
1200, 45, 300, 90, 2500, 150, 60, 700, 35, 220, 400, 80, 1600, 120, 55, 500,
260, 70, 900, 180. $\bar m = \sum_r \Pr(r)\, m_r$.

### 4.4 Noise features

`n_noise_features` $= k$ columns `aux_01`…`aux_k` (neutral names, so they do
not reveal themselves): $\text{aux}_j = \rho_j u_j + \sqrt{1 - \rho_j^2}\,
\varepsilon_j$, $\varepsilon_j \sim N(0, 1)$, where $u_j$ is a fixed
standardisation of a real feature, cycling through `driver_age`,
`bonus_malus`, `vehicle_age`, `density` (log), `vehicle_power`, and
$\rho_j = 0.5\,\min(d, 1.9)$ for odd $j$, 0 for even $j$. The standardisation
constants are fixed numbers (population mean and sd of the transform; values
set in v0.1), so the values never depend on the sample. Noise features never
enter λ.

### 4.5 Exposure

$\text{days} = 365$ with probability `full_year_share` (default 0.25, prov.),
otherwise $1 + \min(363, \lfloor 364 \cdot \text{Beta}(0.9, 1.3) \rfloor)$;
$e = \text{days}/365$. Independent of the features in v0.1 (D-021).

## 5. True frequency

### 5.1 Transforms and the linear design

| Feature | $t_j$ | Sign of linear effect |
| --- | --- | --- |
| `driver_age` | $A$ | − |
| `licence_years` | $L$ | − |
| `bonus_malus` | $\log(\text{BM}/100)$ | + |
| `vehicle_age` | $V$ | − |
| `vehicle_power` | $P$ | + |
| `density` | $\log D$ | + |

The linear design $X_\text{lin}(x)$ is: intercept, $t_j(x)$ for the six numeric
features, one-hot columns for `vehicle_brand`, `fuel`, `region` without their
reference levels. `area` does not enter the truth (it is a coarsening of
density) but remains available to models. `PoissonGLM` uses exactly this
design (D-025).

### 5.2 Component `lin`

$$
r_\text{lin}(x) = \sum_j b_j \frac{t_j(x) - c_j}{\sigma_j} + \sum_{v} \gamma_{v, x_v},
\qquad
z_\text{lin} = \frac{r_\text{lin} - \operatorname{mean}_R r_\text{lin}}{\operatorname{sd}_R r_\text{lin}}
$$

- $c_j, \sigma_j$: mean and sd of $t_j$ on $R$ (scaling only).
- $b_j = \text{sign}_j \cdot U_j$, $U_j \sim \text{Uniform}(0.3, 1.0)$ from
  `lin/<feature>`.
- $\gamma_{v,l} \sim N(0, \tau_v^2)$ for every level $l$ (reference included)
  from `lin/<variable>`; $\tau$ = 0.25 (brand), 0.20 (fuel), 0.30 (region).

### 5.3 Component `nonlin`

**Smooth part.** For `driver_age`, `vehicle_age`, `bonus_malus`, `density`:
a cubic B-spline $f_j$ on the range of $t_j$ (inputs clamped to the range) with
6 interior knots at positions drawn uniformly in the central 90 % of the range
(sorted; from `nonlin/<feature>`). Coefficients are an anchor plus noise:
$\beta_j = \beta_j^\text{anchor} + 0.5\, \operatorname{sd}(\beta_j^\text{anchor})\,
\xi$, $\xi \sim N(0, I)$, where $\beta_j^\text{anchor}$ is the least-squares fit
of the anchor shape on a fine grid. Anchor shapes:

| Feature | Anchor $a(t)$ | Shape |
| --- | --- | --- |
| `driver_age` | $e^{-(A-18)/7} + 0.3 \max(0, (A-70)/20)^2$ | high for young drivers, slight rise after 70 |
| `vehicle_age` | $-(1 - e^{-V/4})$ | decreasing, saturating |
| `bonus_malus` | $\log(\text{BM}/50)^2$ | convex increasing |
| `density` | $-e^{-\log D / 3}$ | concave increasing |

Shape weights $\omega_j \sim \text{Uniform}(0.5, 1.5)$. The DGP knots are random
per world and do not coincide with `PoissonGAM`'s knots (D-022).

**Step part** (only if `step_share` $q > 0$). For `driver_age`, `vehicle_age`,
`bonus_malus`: a piecewise-constant function with two thresholds at random
quantiles in $[0.2, 0.8]$ of $t_j$ on $R$ and $N(0, 1)$ levels per segment
(from `nonlin/steps_<feature>`), weights $\omega'_j \sim \text{Uniform}(0.5, 1.5)$.

**Orthogonalisation** (D-016). With $\operatorname{res}(y \mid M)$ the
least-squares residual of $y$ on the columns of $M$ over $R$, and
$\operatorname{std}(\cdot)$ standardisation to mean 0, sd 1 on $R$:

$$
g_\text{smooth} = \operatorname{std}\,\operatorname{res}\Big(\sum_j \omega_j f_j \,\Big|\, X_\text{lin}\Big),
\qquad
g_\text{step} = \operatorname{std}\,\operatorname{res}\Big(\sum_j \omega'_j s_j \,\Big|\, [X_\text{lin}, g_\text{smooth}]\Big)
$$

$$
z_\text{nonlin} = \operatorname{std}\big(\sqrt{1-q}\, g_\text{smooth} + \sqrt{q}\, g_\text{step}\big)
$$

The residualisation coefficients are part of the world and stored in the card:
$z_\text{nonlin}(x)$ is a function of $x$ for any policy, not only for $R$.

### 5.4 Component `inter`

Whitelists *(prov.)*:

| # | Pairs (order 2) | Triples (order 3) |
| --- | --- | --- |
| 1 | driver_age × vehicle_power | driver_age × vehicle_power × density |
| 2 | density × vehicle_age | bonus_malus × driver_age × density |
| 3 | bonus_malus × driver_age | vehicle_age × fuel × vehicle_power |
| 4 | vehicle_age × fuel | driver_age × licence_years × bonus_malus |
| 5 | driver_age × density | |
| 6 | vehicle_power × vehicle_brand | |
| 7 | licence_years × bonus_malus | |
| 8 | region × vehicle_age | |

The world takes the first `n_interactions` entries of a permutation of the
whitelist for `interaction_order` (`inter/pairs` or `inter/triples`). Term $k$
is a product of factors: a numeric factor is $t_j$ standardised on $R$; a
categorical factor has $N(0, 1)$ level scores (from `inter/term_<kk>`),
standardised on $R$. Term weights $\omega''_k \sim \text{Uniform}(0.5, 1.5)$.

$$
z_\text{inter} = \operatorname{std}\,\operatorname{res}\Big(\sum_k \omega''_k \prod_{j \in k} \phi_{kj}(x_j) \,\Big|\, [X_\text{lin},\ z_\text{nonlin},\ S]\Big)
$$

where $S$ contains an additive basis for every feature in the selected terms:
cubic B-splines with 8 degrees of freedom at quantile knots of $R$ for numeric
features and one-hot columns for categorical ones. The residual is a pure
interaction: no additive model in those features can represent it.

### 5.5 Linear predictor, intercept, counts

$$
\eta = \sqrt{w_\text{lin}}\, z_\text{lin} + \sqrt{w_\text{nonlin}}\, z_\text{nonlin} + \sqrt{w_\text{inter}}\, z_\text{inter},
\qquad
\tilde\eta = \eta / \operatorname{sd}_R(\eta)
$$

On $R$ the components are centred and mutually orthogonal, so
$\operatorname{Var}_R(\eta) = \sum_k w_k = 1$ and $w_k$ are exact variance
shares; the division by $\operatorname{sd}_R(\eta)$ only absorbs rounding.

$$
\log \lambda_i = \beta_0 + s\, \tilde\eta_i,
\qquad
\beta_0 = \log(\texttt{target\_freq}) - \log \frac{\sum_{R} e\, \exp(s \tilde\eta)}{\sum_R e}
$$

so that the exposure-weighted mean of λ on $R$ equals `target_freq` (D-021).

$$
\Theta_i \sim \text{Gamma}(1/\varphi,\ \text{scale } \varphi) \ (\varphi > 0), \quad \Theta_i \equiv 1 \ (\varphi = 0);
\qquad
N_i \mid x_i, \Theta_i \sim \text{Poisson}(e_i \lambda_i \Theta_i)
$$

λ is not rounded before sampling (D-015); `lambda_true` stores exactly the λ
used. The oracle is $\lambda_i$, not $\lambda_i \Theta_i$: Θ cannot be
recovered from the features.

### 5.6 Reference sample

$R$ consists of $n_R = 200\,000$ policies drawn by the same feature and exposure
sampler as the portfolio, from world streams `ref/<feature>` and
`ref/exposure`; noise features are not drawn. $R$ depends on `dgp_seed` and the
knobs (`dependence_strength`, `full_year_share`), not on `seed` or
`n_policies`. Components with zero weight are not evaluated and their streams
are not used (D-024).

Cost: the residualisations are least-squares problems on $200\,000 \times
\lesssim 120$ matrices, about a second, once per task.

### 5.7 Knob validation (v0.1)

| Knob | Valid values |
| --- | --- |
| `target_freq` | $(0, 2]$ |
| `signal_strength` | $(0, 3]$ |
| `weights` | three numbers ≥ 0 summing to 1 (±1e-9) |
| `n_interactions` | integer, 0 … whitelist size; must be ≥ 1 if $w_\text{inter} > 0$ |
| `interaction_order` | 2 or 3 |
| `step_share` | $[0, 1]$ |
| `frailty_var` | $[0, 10]$ |
| `n_noise_features` | integer, 0 … 200 |
| `dependence_strength` | $[0, 2]$ |
| `full_year_share` | $[0, 1]$ |
| `n_policies` | integer ≥ 1 |

An unknown key raises `ValueError` naming the closest valid key; a knob from a
future version raises `NotImplementedError` whenever it is present (D-024).

## 6. Output tables (v0.1)

- `policies`: `policy_id` (int64, 1…n), the features of §4, `exposure`,
  `claim_count` (int64).
- `truth`: `policy_id`, `lambda_true` (float64). Never part of `X`.

## 7. Levels 0–2 *(prov.)*

| Level | $w$ (lin / nonlin / inter) | $\varphi$ | `n_noise_features` | `n_interactions` | `step_share` | Expected winner |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 / 0 / 0 | 0.1 | 0 | 0 | 0 | GLM ≈ oracle |
| 1 | 0.4 / 0.6 / 0 | 0.3 | 0 | 0 | 0 | GAM |
| 2 | 0.3 / 0.3 / 0.4 | 0.3 | 10 | 3 (order 2) | 0.3 | GBM |

All levels: `target_freq` 0.10, `signal_strength` 0.6, `dependence_strength`
1.0, `full_year_share` 0.25.

## 8. Evaluation

`evaluate(pred_rate, on=data)` takes predicted annual frequencies
$\hat\lambda_i > 0$, one per policy of `data`, and accounts for exposure
itself.

### 8.1 Expected excess deviance

$$
\Delta_i = 2 e_i \left[\lambda_i \log\frac{\lambda_i}{\hat\lambda_i} - \lambda_i + \hat\lambda_i\right],
\qquad
\text{Excess}(\hat\lambda) = \frac{\sum_i \Delta_i}{\sum_i e_i}
$$

$\Delta_i = \mathbb E\big[d(N_i, e_i\hat\lambda_i) - d(N_i, e_i\lambda_i) \,\big|\,
x_i\big]$, where $d$ is the Poisson unit deviance; this holds for any
distribution of $N_i$ with mean $e_i\lambda_i$, including the Θ mixture (the
Poisson deviance is a Bregman divergence). $\Delta_i \ge 0$, with equality iff
$\hat\lambda_i = \lambda_i$.

### 8.2 Score

$$
c^* = \frac{\sum_i e_i \lambda_i}{\sum_i e_i},
\qquad
\text{Score} = 1 - \frac{\text{Excess}(\hat\lambda)}{\text{Excess}(c^*)}
$$

$c^*$ minimises Excess over constants ($\partial_c \sum_i 2e_i(c - \lambda_i \log
c) = 0$). Score is 1 for the oracle, 0 for $c^*$, and slightly negative for
the `Null` baseline fitted on train (D-017).

### 8.3 Other `Report` fields

- `observed_deviance` $= \sum_i d(N_i, e_i\hat\lambda_i) / \sum_i e_i$ and
  `oracle_observed_deviance` (same with $\lambda_i$), with $0 \log 0 = 0$.
- `gini_ratio` = Gini(λ̂) / Gini(λ). The concentration curve of a ranking
  puts cumulative exposure on the x-axis and cumulative $e_i\lambda_i$ on the
  y-axis, policies sorted by decreasing ranking score; policies with equal
  scores form one linear segment. Gini $= 2\int_0^1 (C(u) - u)\,du$. With
  exposure on the x-axis the curve sorted by λ dominates every other curve, so
  `gini_ratio` $\le 1$; a constant prediction has Gini 0 (D-019).
- `calibration`: $\sum e\hat\lambda / \sum e\lambda$ overall and within deciles
  of λ̂ defined by exposure-weighted quantiles (ties kept in one decile), plus
  $\max_\text{deciles} |\log(\text{ratio})|$.

### 8.4 Coefficient recovery (baselines helper, level 0)

At level 0, $\eta = z_\text{lin}$, so the truth is log-linear in $X_\text{lin}$:

$$
\log\lambda = \alpha + \sum_j \beta_j t_j + \sum_v \sum_{l \ne \text{ref}_v} \delta_{v,l}\, \mathbb 1[x_v = l]
$$

with $k = s / (\operatorname{sd}_R r_\text{lin} \cdot \operatorname{sd}_R \eta)$,
$\beta_j = k\, b_j / \sigma_j$,
$\delta_{v,l} = k(\gamma_{v,l} - \gamma_{v,\text{ref}_v})$,
$\alpha = \beta_0 + k\big(\sum_v \gamma_{v,\text{ref}_v} - \operatorname{mean}_R r_\text{lin} -
\sum_j b_j c_j / \sigma_j\big)$.
For $w_\text{lin} < 1$ the card stores the same quantities multiplied by
$\sqrt{w_\text{lin}}$ as "effective linear coefficients" (excluding α).

The helper fits `PoissonGLM` and reports estimates, robust (sandwich) standard
errors, true values, z-scores, the share within 2 SE (diagnostic), and the joint
Wald statistic $W = (\hat\beta - \beta)^\top \hat\Sigma^{-1} (\hat\beta - \beta)
\sim \chi^2_p$ with its p-value (D-018).

### 8.5 Monte Carlo check of the metric

For fixed λ̂ and λ, the mean over 1 000 simulated count vectors of
$\big[\sum_i d(N_i, e_i\hat\lambda_i) - \sum_i d(N_i, e_i\lambda_i)\big] / \sum_i e_i$
converges to Excess.

## 9. Acceptance protocol for v0.1

- **Data:** `n_policies` 200 000, `seed` 0, `split("random", test_size=0.2)`;
  Scores on the test part.
- **Worlds:** presets are tuned on `dgp_seed` 0–99; the criteria are checked on
  `dgp_seed` 1000–1019, which are not used while tuning (D-023).
- **Level 0:** `PoissonGLM` Score ≥ 0.95 in each acceptance world; coefficient
  recovery: Wald p ≥ 0.001 in each of the 20 worlds.
- **Levels 1 and 2:** the expected winner has the best Score among the
  baselines in at least 18 of 20 worlds, and its median Score exceeds the
  second-best median by ≥ 0.05.
- **Frequency:** on 1 000 000 policies (`dgp_seed` 1000, `seed` 0, levels 0–2)
  ΣN / Σe is within ±2 % of `target_freq`.

**Feasibility estimates.** For log-normal λ with log-sd $s$, Excess($c^*$) per
unit exposure ≈ $\mathbb E[\lambda]\, s^2 = 0.1 \cdot 0.36 = 0.036$; with 40 000
test policies (Σe ≈ 22 000) the summed Excess($c^*$) ≈ 800. A correctly
specified GLM with $p \approx 40$ parameters fitted on 160 000 policies has an
expected summed test Excess ≈ $p \cdot n_\text{test}/n_\text{train} = 10$, so
Score ≈ 0.99. The relative sd of ΣN/Σe on 1 M policies is about 0.5 %
(Poisson and Θ noise, plus about 0.15 % from the finite reference sample), so
±2 % is a 4-sigma band.

## 10. Severity preview (v0.2)

For $\Theta \sim \text{Gamma}(1/\varphi, \text{scale } \varphi)$,
$\mathbb E[\Theta^r] = \varphi^r\, \Gamma(1/\varphi + r) / \Gamma(1/\varphi)$
for $r > -1/\varphi$, hence

$$
\frac{\mathbb E[\Theta^{1+\rho}]}{\mathbb E[\Theta^{\rho}]} = 1 + \rho\varphi,
\qquad
\texttt{pp\_true} = \lambda\mu(1 + \rho\varphi),
\qquad
\texttt{mu\_true} = \mu(1 + \rho\varphi)
$$

valid for $\rho > -1/\varphi$ (validation constraint on
`freq_sev_dependence`). `mu_true` is the claim-weighted expected severity: what a
severity model fitted on claims estimates.

To settle in v0.2: tail model (a mixture whose Pareto component itself has
mean 1 is not a tail; proposal: splice a Pareto tail above a high quantile of
the body, then rescale to mean 1); knobs for `s_sev` and target mean severity;
Tweedie power for the pure-premium metric; weighting of the severity metric by
expected counts $e\lambda$ rather than observed $N$ (removes noise); how
severity is "switched off" for the v0.2 equality criterion.

## 11. Open items

- Calibration targets and sources for §4 (owner; see calibration.md).
- Whether to add Python 3.15 to CI.
- Standardisation constants for noise features (§4.4), fixed in v0.1.
