# insbench specification: data generating process and evaluation

Status: **the specification of v0.1 and v0.2, in agreement with the code of
those versions** (v0.2, severity and pure premium: §10, which extends and
overrides the earlier sections where they disagree). Requirements come from [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md);
deviations and their reasons are in [decisions.md](decisions.md) (cited as
D-0xx). Numbers marked *(prov.)* are provisional: the feature-distribution
parameters have no calibration source yet (see
[calibration.md](calibration.md)). The level presets of §7 were tuned on
`dgp_seed` 0–99 against the class-ceiling criteria of §9 (D-023, D-053). This
text includes the revision of 2026-12-12, whose design the owner approved
after the review of v0.1: shape-constrained `nonlin` without
residualisation, signed interaction terms, `dependence_strength` as a
per-feature coupling probability, a reference sample that does not depend on
the portfolio knobs, and levels defined by class ceilings (§8.7) instead of an
expected winner (D-051 to D-060; D-052 and D-053 are implementation and tuning
decisions within that design). The design keeps the saturation of D-027,
which for splines now acts on the coefficients (D-052). D-028 (level 1 at
`signal_strength` 0.45) is reverted (D-053). After the review of the
revision, `inter` is residualised only on additive functions of the features
of its own terms (§5.4; D-063, which revises D-016 for `inter`; approved by
the owner on 2026-12-12). The owner decisions still open for this text are
the calibration of §4, of the level presets and of the provisional priors,
and for v0.2 the acceptance criterion "Severity coefficients" of §10.10,
which fails in acceptance world 1015 (D-071), and the severity priors
(§11).

High-cardinality features and time (v0.3) and data defects (v0.4) are out of
scope here.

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
| $w = (w_\text{lin}, w_\text{nonlin}, w_\text{inter})$ | nominal weights of the components (§5.5) |
| $q$ | `step_share` |
| $d$ | `dependence_strength`: for each coupled feature separately, the probability that a policy's value follows its actual parent (§4) |
| $R$ | reference sample, $n_R = 200\,000$ policies drawn from the world (§5.6) |
| $\operatorname{mean}_R$, $\operatorname{sd}_R$ | mean and population standard deviation (ddof = 0) over $R$ |
| $\operatorname{std}(v)$ | $(v - \operatorname{mean}_R v) / \operatorname{sd}_R v$ |
| $\operatorname{sat}(v)$ | $3 \tanh(v / 3)$, the saturation (D-027) |
| $\operatorname{res}(y \mid M)$ | least-squares residual of $y$ on an intercept and the columns of $M$ over $R$ (§5.1) |
| $t_j(x)$ | fixed transform of numeric feature $j$ (§5.1) |
| $c_j$, $\sigma_j$ | $\operatorname{mean}_R t_j$ and $\operatorname{sd}_R t_j$ |
| $X_\text{lin}$ | the linear design (§5.1) |

$\operatorname{sat}$ is close to the identity in the bulk
($\operatorname{sat}(1) = 0.96$), odd, increasing and bounded by 3.

## 2. Randomness

All randomness comes from named streams in `insbench.rng` (D-008):

```text
SeedSequence(entropy=seed, spawn_key=(domain, crc32(root), crc32(sub), ...))
bit generator: PCG64DXSM
```

- **World streams** (`domain = 0`) are fed by `dgp_seed`; **sample streams**
  (`domain = 1`) by `seed`. Seeds are integers in $[0, 2^{128})$.
- Roots are registered in `insbench.rng.STREAMS` (append-only): `lin`,
  `nonlin`, `inter`, `ref` (world); `features`, `exposure`, `frailty`,
  `claims`, `split`, and `corruption`, reserved for v0.4 (sample). v0.2
  appends `sev_lin`, `sev_nonlin`, `sev_inter` (world) and `amounts`
  (sample), §10.2.
- Every quantity that may grow later gets its own sub-stream, so growth never
  shifts existing draws: one stream per feature, per noise column, per
  interaction term.
- Every sample generator is used for exactly one vectorised draw, of length
  $n$ (of length $M = \sum_i N_i$ for `amounts`, §10.2), so a task with
  fewer policies is a prefix of a task with more (features, exposure, truth,
  counts and claims; not the split), at every knob setting. A stream that needs two draws spawns two child generators
  (`numpy.random.Generator.spawn`, children of its `SeedSequence`) and makes
  one draw with each, first child first; a spawned child counts as one
  generator. Two draws in a row from one generator would not be
  prefix-stable: numpy's Beta, Gamma and binomial samplers use rejection, so
  the second draw would start at a position that depends on $n$ (D-055).
- Selections are prefix-stable: interaction terms are the first
  `n_interactions` entries of a world-specific permutation of the whitelist, so
  raising `n_interactions` keeps the existing terms.
- Integer and categorical columns are produced by integer primitives
  (`integers`, `poisson`, `binomial`), by comparing uniforms with probability
  tables (inverse CDF), by `floor` of a continuous variate, or by integer
  arithmetic. They are never produced by rounding the result of a
  transcendental function at a point where an exact tie is plausible. IEEE
  basic operations (+, −, ×, ÷, `floor` of their result) are identical on
  every platform; `exp`, `log` and `pow` may differ in the last bit.

Stream map for v0.1. The order of the draws matters only within a stream.

| Stream | Domain | Draws, in order | Used for |
| --- | --- | --- | --- |
| `ref/<feature>` | world | as `features/<feature>` at $d = 1$, $n_R$ policies | features of $R$ |
| `ref/exposure/full`, `ref/exposure/partial` | world | as `exposure/...` | exposure of $R$ |
| `lin/<numeric feature>` | world | 1 uniform | magnitude of $b_j$ |
| `lin/<categorical feature>` | world | 1 standard normal per level | level effects $\gamma$ |
| `nonlin/<feature>` (4 smooth features) | world | 6 uniforms, 10 standard normals, 1 uniform | knots, coefficient noise, weight $\omega_j$ |
| `nonlin/steps_<feature>` (2 step features, only if $q > 0$) | world | 2 uniforms, 3 standard normals, 1 uniform | quantile levels, segment levels, weight $\omega'_j$ |
| `inter/pairs` or `inter/triples` | world | 1 uniform per whitelist entry | permutation of the whitelist |
| `inter/term_<kk>` | world | 1 uniform, then 1 standard normal per level of each categorical factor, in factor order, then 1 uniform | weight $\omega''_k$, level scores, sign $\sigma_k$ |
| `features/<feature>` | sample | one draw per policy (Beta, exponential, Poisson, Gamma, binomial, uniform or normal, §4) | the nine sampled features |
| `features/couple_<child>` (5 coupled features, only if $0 < d < 1$) | sample | 1 uniform per policy | coupling indicator of `<child>` (§4) |
| `features/ghost_licence_years` (only if $d < 1$) | sample | 2 spawned children: 1 Beta(2.0, 3.2), then 1 exponential (mean 3) per policy | ghost parent $L'$ of `bonus_malus` |
| `features/ghost_driver_age` (only if $d < 1$) | sample | 1 Beta(2.0, 3.2) per policy | ghost parent $A'$ of `vehicle_power` |
| `features/ghost_vehicle_power` (only if $d < 1$) | sample | 2 spawned children: 1 Beta(2.0, 3.2), then 1 binomial per policy | ghost parent $P'$ of `vehicle_brand` |
| `features/ghost_vehicle_age` (only if $d < 1$) | sample | 1 Gamma(1.6, scale 4.5) per policy | ghost parent $V'$ of `fuel` |
| `features/ghost_region` (only if $d < 1$) | sample | 1 uniform per policy | ghost parent $r'$ of `density` |
| `features/aux_<jj>` | sample | 1 standard normal per policy | noise feature `aux_jj` |
| `exposure/full`, `exposure/partial` | sample | 1 uniform; 1 Beta(0.9, 1.3) per policy | exposure (§4.5) |
| `frailty` | sample | 1 Gamma per policy, only if $\varphi > 0$ | $\Theta$ |
| `claims` | sample | 1 Poisson per policy | $N$ |
| `split/random` | sample | 1 uniform per policy | train/test split (§3.1) |
| `sev_lin/...`, `sev_nonlin/...`, `sev_inter/...` | world | as the frequency roots | true severity (§10.2) |
| `amounts` | sample | 1 `integers(0, 2**52)` per claim | claim amounts (§10.4) |

The nine sampled features are `driver_age`, `licence_years`, `bonus_malus`,
`vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `region` and
`density`; `area` is derived from `density` and has no stream. `<kk>` counts
the selected terms from `01` in order of selection; it is not the whitelist
position. Components with zero weight create none of their streams (D-024).
The coupling and ghost streams are used only by a portfolio with $d < 1$;
$R$ is always drawn at $d = 1$ (§5.6) and never uses them.

## 3. Pipeline

```text
knobs + overrides ──validate──▶ world (dgp_seed) ──▶ portfolio (seed) ──▶ truth ──▶ claims (seed) ──▶ task ──▶ report
                                 │                       features, exposure     λ        Θ, N          split    metrics vs λ
                                 └ reference sample R, coefficients, functions, normalisation, β₀
```

The world depends on `dgp_seed` and the knobs of the truth only, not on
`seed`, `n_policies` or the portfolio knobs `dependence_strength` and
`full_year_share` (§5.6). The truth is a deterministic function of the world
and the features. Models see train and test data without the truth; `metrics`
compares their predictions with λ and, since v0.2, with `mu_true` and
`pp_true` (§10.7); the claims step also draws the amounts (§10.4).

### 3.1 Random split

`Task.split("random", test_size)` with `test_size` in $(0, 1)$: the test part
has $n_\text{test} = \lfloor \texttt{test\_size} \cdot n + 1/2 \rfloor$
policies, and both parts must be non-empty (`ValueError` otherwise). One
uniform per policy is drawn from `split/random`; the test part is the
$n_\text{test}$ policies with the smallest draws (ties to the smaller
`policy_id`). Both parts are sorted by `policy_id`. The split depends only on
`seed`, $n$ and `test_size`, not on `dgp_seed` or the knobs, and the test
part for a larger `test_size` contains the test part for a smaller one.
`"out_of_time"` arrives in v0.3 (`NotImplementedError`).

## 4. Features and exposure (v0.1)

The DAG and its parameters are the same in every world (D-020). Five
features are *coupled* to a parent: `bonus_malus` ← `licence_years`,
`vehicle_power` ← `driver_age`, `vehicle_brand` ← `vehicle_power`, `fuel` ←
`vehicle_age`, `density` ← `region`. $d \in [0, 1]$ (default 1) is, for each
of the five coupled features separately, the probability that a policy's
value follows its actual parent (D-055); it is not a share of policies whose
features follow all couplings. For each coupled child, policy $i$ is coupled
if $u_i < d$, with $u_i \sim U[0, 1)$ from `features/couple_<child>`,
independently across children; otherwise the child is drawn from a
*ghost* parent: the parent of an independent policy, drawn from the parent's
own marginal from `features/ghost_<parent>` (§2) by the parent's own
definition below ($L'$ from a ghost age and a ghost delay, $A'$, $P'$ from a
ghost age and the binomial of `vehicle_power`, $V'$, $r'$). The coupling
formulas below contain no $d$; for a coupled feature, the parent value in its
definition ($L$, $A$, $P$, $V$, $r$) is the one the policy uses, actual or
ghost. Where a coupling or ghost stream is used, it is drawn for every
policy, coupled or not.

Consequences:

- The marginal distribution of every DAG feature (the nine sampled features
  and `area`) is the same at every $d$: the ghost has the parent's marginal,
  and the child's conditional distribution given the parent value used does
  not depend on $d$. The odd noise features are the exception: their
  correlation with their base feature is $0.5\, d$ (§4.4), so their marginal
  shape depends on $d$ (normal at $d = 0$).
- For each edge the joint distribution of child and parent is $d$ times the
  joint at $d = 1$ plus $1 - d$ times the product of the marginals, so
  $\operatorname{Cov}(g(\text{child}), h(\text{parent})) = d \cdot
  \operatorname{Cov}_1$ for any functions $g, h$. Along the chain
  `driver_age` → `vehicle_power` → `vehicle_brand` the two indicators are
  independent, so the covariance of age and brand is proportional to $d^2$;
  only a share $d^5$ of policies follows all five couplings.
- The uniforms $u_i$ do not depend on $d$, so for one `seed` the policies
  coupled for a child at a smaller $d$ stay coupled at a larger one.
  `bonus_malus` and `vehicle_brand` are nevertheless not paired across values
  of $d$: the claim count behind `bonus_malus` (§4.1) comes from one
  vectorised Poisson draw whose positions in the stream shift when an earlier
  policy's rate changes, and a brand follows the power actually drawn.
- $d = 1$ uses no coupling or ghost stream and is bit-identical to the sampler
  before the revision of 2026-12-12 (level presets, golden data of level 0);
  $d = 0$ uses the ghost streams but no coupling stream.
- The logical constraints (licence ≤ age − 18, area derived from density) and
  the delay between the 18th birthday and the licence are not couplings:
  corr(age, licence) = 0.98 at every $d$, outside the knob's scope.

| Column | dtype | Definition *(all parameters prov.)* |
| --- | --- | --- |
| `driver_age` $A$ | int64 | $A = \min(90,\ 18 + \lfloor 73 B \rfloor)$, $B \sim \text{Beta}(2.0, 3.2)$ |
| `licence_years` $L$ | int64 | $L = \max(0,\ A - 18 - \lfloor E \rfloor)$, $E \sim \text{Exp}(\text{mean } 3)$ (years between 18th birthday and licence) |
| `bonus_malus` | int64 | see §4.1 |
| `vehicle_age` $V$ | int64 | $V = \min(30, \lfloor G \rfloor)$, $G \sim \text{Gamma}(1.6,\ \text{scale } 4.5)$ |
| `vehicle_power` $P$ | int64 | $P = 4 + \text{Binomial}(11, p)$, $\operatorname{logit} p = \operatorname{logit} 0.22 + 0.25\,(A - 45)/14$ |
| `vehicle_brand` | categorical, `B01`–`B12` | multinomial logit, §4.2 |
| `fuel` | categorical, `petrol`, `diesel`, `hybrid` | multinomial logit relative to petrol: diesel $0.1 + 0.04\,(V-7)$, hybrid $-2.0 - 0.30\,(V-3)$ |
| `region` | categorical, `R01`–`R20` | $\Pr(r) \propto r^{-0.8}$ |
| `density` $D$ | float64 | $\log D = m_r + 1.1 Z$, $Z \sim N(0, 1)$, then $D$ clipped to $[1, 30\,000]$; $m_r$ in §4.3 |
| `area` | ordered categorical `A`–`F` | from $D$: A < 50 ≤ B < 200 ≤ C < 500 ≤ D < 2000 ≤ E < 10 000 ≤ F |
| `aux_01`… | float64 | noise features, §4.4 |
| exposure $e$ | float64 | §4.5 |

Columns of `X` in this order; noise features last. Categorical columns use
fixed category lists; the first category is the reference level in one-hot
designs. `vehicle_brand`, `fuel` and `region` are drawn by inverse CDF: one
uniform per policy compared with the (row-wise) cumulative probabilities.

Exact population values, the same at every $d$ (computed from the
distributions above, recomputed by `tests/test_portfolio.py`): driver age
mean 45.58, sd 14.27; licence years mean 25.11, corr(age, licence) 0.980;
bonus-malus mean 57.40, sd 14.16, at 50 for 63.85 %, 90th percentile 76;
vehicle age mean 6.68, sd 5.593; power mean 6.47, sd 1.463; fuel petrol /
diesel / hybrid 45.45 / 49.88 / 4.67 %; density median 261.7 (5–95 %:
16.2–4 603), log density mean 5.586, sd 1.745; area shares A–F 18.49 / 26.18
/ 17.98 / 23.73 / 12.23 / 1.39 %; exposure mean 0.5570 years with 25 % full
years. At $d = 1$ the correlations of the coupled pairs are −0.517
(licence years, bonus-malus), 0.338 (age, power), 0.221 (power, brand code
B01 = 0 … B12 = 11), −0.164 (vehicle age, hybrid indicator) and 0.777
($m_r$, log density); at other $d$ each is $d$ times this value.

### 4.1 Bonus-malus (integer arithmetic)

A table $T[l, k]$ for $l \in 0..13$, $k \in 0..8$: start at 100; apply
$b \leftarrow \max(50, \lfloor 95 b / 100 \rfloor)$ $l$ times (claim-free
years), then $b \leftarrow \min(230, \lfloor 125 b / 100 \rfloor)$ $k$ times
(recent penalised claims).

`bonus_malus` $= T[\min(13, L), K]$ with
$K = \min(8, \text{Poisson}(0.20 + 0.15\, \mathbb 1[L < 3]))$ from
`features/bonus_malus`, where $L$ is the licence years the policy uses
(actual, or the ghost $L'$).

### 4.2 Vehicle brand

$\Pr(b \mid P) \propto \pi_b \exp\{\alpha_b (P - 6.4)/2\}$, $P$ the power the
policy uses, with

| | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B09 | B10 | B11 | B12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\pi_b \propto$ | 12 | 10 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 3 | 2 | 1 |
| $\alpha_b$ | −0.6 | −0.4 | −0.3 | −0.2 | −0.1 | 0 | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 |

### 4.3 Region medians of density

$m_r = \log(\text{median}_r)$ with medians (people/km², R01…R20):
1200, 45, 300, 90, 2500, 150, 60, 700, 35, 220, 400, 80, 1600, 120, 55, 500,
260, 70, 900, 180; $r$ is the region the policy uses.

### 4.4 Noise features

`n_noise_features` $= k$ columns `aux_01`…`aux_k` (neutral names, so they do
not reveal themselves): $\text{aux}_j = \rho_j u_j + \sqrt{1 - \rho_j^2}\,
\varepsilon_j$, $\varepsilon_j \sim N(0, 1)$ from `features/aux_<jj>`, with
$\rho_j = 0.5\, d$ for odd $j$ and 0 for even $j$. $u_j = (g(x) -
\mu)/\tau$ is a fixed standardisation of base feature number $(j - 1) \bmod 5$
of this table:

| # | Base feature | $g(x)$ | $\mu$ | $\tau$ |
| --- | --- | --- | --- | --- |
| 0 | `driver_age` | $x$ | 45.58 | 14.27 |
| 1 | `bonus_malus` | $x$ (not logged) | 57.40 | 14.16 |
| 2 | `vehicle_age` | $x$ | 6.680 | 5.593 |
| 3 | `density` | $\log x$ | 5.586 | 1.745 |
| 4 | `vehicle_power` | $x$ | 6.473 | 1.463 |

$\mu$ and $\tau$ are the population mean and sd of $g$, the same at every $d$
(§4), rounded to four significant digits; they never depend on the sample.
So $\operatorname{corr}(\text{aux}_j, g)$ is about $\rho_j$: simulated
corr(`aux_01`, `driver_age`) is 0.0, 0.245 and 0.496 at $d$ = 0, 0.5 and 1.
For odd $j$ the marginal of $\text{aux}_j$ therefore depends on $d$: normal
at $d = 0$, part of the base feature's shape otherwise.
At level 2 the correlated columns are `aux_01` (driver_age), `aux_03`
(vehicle_age), `aux_05` (vehicle_power), `aux_07` (bonus_malus) and `aux_09`
(density). Noise features never enter λ.

### 4.5 Exposure

With $u \sim U[0, 1)$ from `exposure/full` and $B \sim \text{Beta}(0.9, 1.3)$
from `exposure/partial`, both drawn for every policy:
$\text{days} = 365$ if $u < \texttt{full\_year\_share}$ (default 0.25,
prov.), otherwise $1 + \min(363, \lfloor 364 B \rfloor)$; $e =
\text{days}/365$. Exposure is independent of the features in v0.1 (D-021).
Changing `full_year_share` never reshuffles the partial terms.

## 5. True frequency

### 5.1 Transforms, linear design and least squares

| Feature | $t_j$ | Sign of linear effect | Logical range of $t_j$ |
| --- | --- | --- | --- |
| `driver_age` | $A$ | − | [18, 90] |
| `licence_years` | $L$ | − | [0, 72] |
| `bonus_malus` | $\log(\text{BM}/100)$ | + | [log 0.5, log 2.3] |
| `vehicle_age` | $V$ | − | [0, 30] |
| `vehicle_power` | $P$ | + | [4, 15] |
| `density` | $\log D$ | + | [0, log 30 000] |

The linear design $X_\text{lin}(x)$ has 39 columns, in this order: `intercept`;
$t_j$ for the six numeric features in the order of the table; one-hot columns
`vehicle_brand[B02]`…`[B12]`, `fuel[diesel]`, `fuel[hybrid]`,
`region[R02]`…`[R20]`. `area` does not enter the truth (it is a coarsening of
density) but remains available to models. `PoissonGLM` uses exactly this
design (D-025).

**Least squares.** The residualisation of `inter` (§5.4) and the linear
share of §5.6 each solve one least-squares problem on $R$ (the additive share
of §5.6 is computed differently, see there): the columns are centred
on $R$ and scaled to unit root mean square, and
$[\text{design} \mid \text{targets}]$ is factorised with one Householder QR
(LAPACK `geqrf`) followed by a triangular solve. Every design is full rank by
construction; there is no rank truncation. The world is refused with
`WorldError` if $n_R$ does not exceed the number of columns, a column is
constant on $R$, a pivot is zero, or the 2-norm condition number of the
centred, scaled design with intercept exceeds $10^4$ (observed values are
below 25).

**Degeneracy guards.** A summand is standardised only if its sd on $R$
exceeds $10^{-4}$ times its natural scale (for a spline, its largest
coefficient); a residual is accepted only if it keeps more than $10^{-6}$ of
the variance of the quantity before residualisation. Both raise `WorldError`
otherwise; neither happens with $n_R = 200\,000$.

**Saturation** (D-027). Every standardised summand of `nonlin` and `inter`
is saturated by $\operatorname{sat}$ and standardised again before it is
weighted: a step function and an interaction product through its values, a
smooth shape through its B-spline coefficients (§5.3); interaction factors
are saturated too (§5.4). Saturation acts on one function of one feature (in
`nonlin`) or one term (in `inter`) at a time, before the residualisation of
`inter`, so `nonlin` stays additive and the residualisation keeps `inter`
orthogonal to the additive functions of its features (§5.4);
$\operatorname{sat}$ is increasing, so it keeps every direction. Every mean
and sd is measured on the values that the evaluation code itself produces on
$R$.

### 5.2 Component `lin`

$$
r_\text{lin}(x) = \sum_j b_j \frac{t_j(x) - c_j}{\sigma_j} + \sum_{v} \gamma_{v, x_v},
\qquad
z_\text{lin} = \operatorname{std}(r_\text{lin})
$$

- $c_j, \sigma_j$ only put the six numeric features on one scale.
- $b_j = \text{sign}_j \cdot U_j$, $U_j \sim \text{Uniform}(0.3, 1.0)$ from
  `lin/<feature>`.
- $\gamma_{v,l} = \tau_v \xi_{v,l}$, $\xi_{v,l} \sim N(0, 1)$, for every level
  $l$ (reference included) from `lin/<variable>`; $\tau$ = 0.25 (brand), 0.20
  (fuel), 0.30 (region).

### 5.3 Component `nonlin`

**Smooth part.** For `driver_age`, `vehicle_age`, `bonus_malus`, `density`:
$f_j$ is a cubic B-spline of $t_j$ on its logical range $[l_j, h_j]$ (§5.1);
arguments are clamped to the range. Knots: $l_j$ and $h_j$ with multiplicity
4, and six interior knots. With $u_{(1)} \le \dots \le u_{(6)}$ the sorted
uniforms from `nonlin/<feature>` and $g = 0.02$,

$$
\kappa_k = l_j + \big(0.05 + 0.9\, p_k\big)(h_j - l_j),
\qquad
p_k = (k - 1)\, g + (1 - 5g)\, u_{(k)},
\qquad k = 1..6,
$$

which is the distribution of six sorted uniform points in the central 90 % of
the range conditional on neighbouring points being at least $g$ (of that
central part) apart. Write $\tau_0, \dots, \tau_{13}$ for the full knot
vector ($l_j$ four times, the six interior knots, $h_j$ four times) and
$\bar\tau_i = (\tau_{i+1} + \tau_{i+2} + \tau_{i+3})/3$, $i = 0..9$, for its
Greville abscissae. Coefficients (10 per feature, indices $0..9$; $c$ are
the noisy ones):

$$
c = \beta_j^\text{anchor} + 0.5\, \operatorname{sd}(\beta_j^\text{anchor})\, \xi,
\qquad \xi \sim N(0, I_{10}),
\qquad \beta_j = C_j(c),
$$

where $\beta_j^\text{anchor}$ is the least-squares fit of the anchor on 1001
equally spaced points of $[l_j, h_j]$ (design: an intercept and all
B-splines but the last, which sum to one), $\operatorname{sd}$ is the
population sd of its 10 entries, and $C_j$ puts the coefficients into the
shape of the feature (`nonlin.SHAPES`; D-051, D-053):

| Feature | Anchor $a(t)$ | Shape | $C_j(c)$ |
| --- | --- | --- | --- |
| `driver_age` | $e^{-(A-18)/8} + \max(0, (A-30)/60)^2$ | valley: minimum at $A = 41.7$, value 1.0 at 18 and at 90 | valley rule below |
| `vehicle_age` | $-(1 - e^{-V/2.5})$ | decreasing, saturating | $c$ sorted descending |
| `bonus_malus` | $\log(\text{BM}/50)^2 = (t + \log 2)^2$ | increasing, convex | $c$ sorted ascending |
| `density` | $-e^{-\log D / 3}$ | increasing, concave | $c$ sorted ascending |

**Valley rule** (D-052). Let $i_0$ be the first index of the smallest entry of
$\beta_j^\text{anchor}$ (fixed by the knots). The left part
$\beta_0, \dots, \beta_{i_0}$ is $c_0, \dots, c_{i_0}$ sorted descending, so
$\beta_{i_0} = \min(c_0, \dots, c_{i_0})$ is the floor. The right part is
rebuilt convex: take the path $p_{i_0} = \beta_{i_0}$, $p_i = c_i$ for $i >
i_0$, its absolute increments $\delta_i = |p_i - p_{i-1}|$ and the gaps
$\Delta\bar\tau_i = \bar\tau_i - \bar\tau_{i-1}$, $i = i_0+1..9$; sort the
slopes $\delta_i / \Delta\bar\tau_i$ ascending to $\psi_{(i_0+1)} \le \dots
\le \psi_{(9)}$ and lay them out again from the floor,

$$
\beta_i = \beta_{i_0} + \rho \sum_{k=i_0+1}^{i} \psi_{(k)} \Delta\bar\tau_k,
\qquad
\rho = \frac{\max(c_9 - \beta_{i_0},\ 0)}{\sum_{k=i_0+1}^{9} \psi_{(k)} \Delta\bar\tau_k},
$$

so the valley ends at $\max(c_9, \beta_{i_0})$: it rises by the net rise of
$c$ from the floor, or stays flat at the floor ($\rho = 0$ when the
denominator is 0, which happens only if the net rise is 0 too). Scaling to
the net rise rather than to the sum of the increments keeps the coefficient
noise from inflating the rise at old ages.

**Why the shapes hold.** The derivative of a cubic B-spline is a quadratic
B-spline whose coefficients are the slopes $(\beta_i - \beta_{i-1}) /
(\bar\tau_i - \bar\tau_{i-1})$ of the coefficient sequence, and a B-spline
has no more sign changes than its coefficients (variation-diminishing
property; B-splines are non-negative). Sorted coefficients therefore give a
monotone function. The valley's slopes are $\le 0$ up to $i_0$ and
non-decreasing and $\ge 0$ after it, so its derivative changes sign at most
once, from negative to positive. This survives adding $a t$ with $a \le 0$,
as `lin` does for `driver_age` (§5.1): the Greville abscissae are the
coefficients of $t$, so $a$ is added to every slope, the left slopes stay
$\le 0$ and the right ones stay non-decreasing.

**Saturation on the coefficients** (D-027, D-052). With $B_{ji}$ the
B-splines of $f_j$,

$$
\tilde f_j = \operatorname{std} \sum_i \beta^\text{sat}_{ji} B_{ji},
\qquad
\beta^\text{sat}_j = C_j\Big(\operatorname{sat}\Big(\frac{\beta_j - \operatorname{mean}_R f_j}{\operatorname{sd}_R f_j}\Big)\Big),
$$

clipped to $[-3, 3]$ against rounding. The B-splines are non-negative and sum
to one, so the saturated shape is bounded by 3 like a saturated value;
$\operatorname{sat}$ is increasing, so sorted coefficients stay sorted
($C_j$ is then a no-op for the monotone shapes). $\operatorname{sat}$ is
concave above zero, so for the valley $C_j$ rebuilds the convex rise once
more. Saturating the values instead, $\operatorname{sat}(\operatorname{std}
f_j)$, flattens the valley's rise near age 90, and the negative linear age
slope of `lin` can then make the main effect fall again after its rise.

Shape weights $\omega_j \sim \text{Uniform}(2, 3)$ for `driver_age`, the main
non-linear rating factor, and $\text{Uniform}(0.5, 1.5)$ for the other three
(`nonlin.SMOOTH_WEIGHT_RANGE`; D-053), at every level that has `nonlin`. The
DGP knots are random per world and do not coincide with `PoissonGAM`'s knots
(D-022).

**Step part** (only if $q > 0$; D-059). For `vehicle_age` and `bonus_malus`
(not `driver_age`: its young-driver effect is in the smooth shape, and a step
after the valley's minimum could break the valley), on the raw scale $x$:
let $v_1 < \dots < v_m$ be the distinct values on $R$, $C(v)$ the number of
policies of $R$ with $x \le v$, and $Q(p)$ the smallest $v_i$ with $C(v_i)
\ge p\, n_R$. Two uniforms from
`nonlin/steps_<feature>` give sorted levels $q_1 \le q_2$ in $[0.2, 0.8]$.
Then

- $a = \min(Q(q_1), v_{m-2})$ and $b = Q(q_2)$;
- atom correction: if $b \le a$, $b$ is the $q_2$-quantile of the policies
  above $a$, the smallest $v_i$ with $C(v_i) \ge C(a) + q_2 (n_R - C(a))$;
- $b$ is clamped to $[\text{next value above } a,\ v_{m-1}]$, so each of the
  segments $x \le a$, $a < x \le b$, $x > b$ holds at least one distinct value
  of $R$;
- fewer than 3 distinct values raise `WorldError`.

$s_j(x) = \ell_1, \ell_2, \ell_3$ on the three segments, where $\ell$ are
three standard normals sorted in the feature's direction (ascending for
`bonus_malus`, descending for `vehicle_age`), so $s_j$ is monotone; weights
$\omega'_j \sim \text{Uniform}(0.5, 1.5)$; the summand is $\tilde s_j =
\operatorname{std}\operatorname{sat}(\operatorname{std} s_j)$.
The levels $q_1, q_2$ lie in $[0.2, 0.8]$, but the realised shares of $R$ at
or below the thresholds do not, because the integer features have atoms
(63.85 % of policies have bonus-malus 50). Over `dgp_seed` 1–40 ($d = 1$), the
share at or below $b$ reached 0.96 (above 0.85 for bonus_malus in 10 of the 40
worlds and for vehicle_age in 2), and the share at or below $a$ reached 0.84.

**Combination**, without residualisation (D-051):

$$
g_\text{smooth} = \operatorname{std} \sum_j \omega_j \tilde f_j,
\qquad
g_\text{step} = \operatorname{std} \sum_j \omega'_j \tilde s_j,
\qquad
z_\text{nonlin} = \operatorname{std}\big(\sqrt{1-q}\, g_\text{smooth} + \sqrt{q}\, g_\text{step}\big)
$$

For $q = 0$, $z_\text{nonlin} = g_\text{smooth}$. $z_\text{nonlin}$ is
additive, has mean 0 and sd 1 on $R$, and is not orthogonal to $X_\text{lin}$:
a monotone shape is largely linear in $t_j$. Over `dgp_seed` 0–19,
$\operatorname{corr}_R(z_\text{lin}, z_\text{nonlin})$ is 0.48 [0.31, 0.67]
at the level-1 preset and 0.58 [0.47, 0.70] at level 2 (median [min, max]),
so the weights are nominal (§5.5) and the shares are measured (§5.6). The
residualisation on $X_\text{lin}$ of D-016, which made the weights exact
variance shares, is gone (D-051): the residual of a near-linear monotone
anchor is a small, noise-dominated U, which made the main effects of
`bonus_malus` and `density` non-monotone.

**Guaranteed directions.** Every factor in front of a summand is
non-negative, and the sign of each feature's linear effect in `lin` (§5.1)
agrees with its shape. So the main effect of every numeric feature (its
`lin` and `nonlin` terms, `World.main_effect`, §5.6) is non-decreasing for
`bonus_malus`, `density` and `vehicle_power`, non-increasing for
`vehicle_age` and `licence_years`, and non-increasing, then non-decreasing
for `driver_age`, on the whole logical range and at every knob setting. For
a feature in no interaction term this is the direction of the truth itself,
for every policy, because $z_\text{inter}$ does not depend on it (§5.4); for
a feature in a term it is the direction of the additive part only.

**Card.** `world["components"]["nonlin"]` holds `step_share`; `smooth` with
the `shapes` and the `mean` and `sd` of their weighted sum; `steps` likewise,
or `null` for $q = 0$; and the `mean` and `sd` of the mix. A smooth shape
stores its `spline` (knots and the constrained coefficients $\beta_j$), the
`mean` and `sd` of $f_j$ on $R$, the `saturated` spline ($\beta^\text{sat}_j$),
its `centre` and `scale` on $R$, the `weight` $\omega_j$ and the `condition`
number of the anchor fit; a step function stores its `feature`,
`thresholds`, `levels`, `mean`, `sd`, `centre`, `scale` and `weight`. There
are no fitted coefficients: $z_\text{nonlin}(x)$ is a function of $x$ for any
policy, not only for $R$.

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

**Selection.** One uniform per whitelist entry from `inter/pairs` (order 2)
or `inter/triples` (order 3); the permutation is the stable argsort of these
uniforms, and the world takes its first `n_interactions` entries.

**Factors and terms.** Term $k$ (weight $\omega''_k \sim \text{Uniform}(0.5,
1.5)$, the first draw of `inter/term_<kk>`) has one factor $\phi_{kj}$ per
feature:

- numeric: $\phi_{kj}(x) = \operatorname{sat}\big((t_j(x) - c_j)/\sigma_j\big)$;
- categorical: level scores $u_l \sim N(0, 1)$ from `inter/term_<kk>` are
  standardised over the policies of $R$ (mean 0 and sd 1 of $u_{x_v}$ on $R$)
  to $\bar u_l$, and $\phi_{kj}(x) = \operatorname{sat}(\bar u_{x_v})$.

Factors are not standardised again after saturation (for bonus_malus a
factor has mean about −0.05 and sd about 0.84 on $R$). The term is

$$
p_k = \prod_{j \in k} \phi_{kj}(x_j),
\qquad
\tilde p_k = \operatorname{std}\operatorname{sat}(\operatorname{std} p_k),
$$

and it enters with a sign $\sigma_k = \pm 1$ (D-054): one more uniform $u$ is
drawn from `inter/term_<kk>` after the level scores, and $\sigma_k = +1$ if
$u < 0.5$, otherwise $-1$, so the construction does not decide which
combinations of extremes are risky. **Prior** *(prov.)*: a term whose
features include both `driver_age` and `vehicle_power` (pair 1, triple 1)
uses the reversed ("youth") driver-age factor $\phi_{kj}(x) =
-\operatorname{sat}\big((A - c_j)/\sigma_j\big)$ and $\sigma_k = +1$, so in
pair 1 a powerful car raises the risk more for a young driver. This holds
for the pair only. In triple 1 the product has a third factor,
$\operatorname{sat}$ of the standardised log density, which is negative for
about half of $R$ (50.3 % of the policies have a log density below its mean
on $R$); for those policies the age × power contrast has the opposite sign.
The triple keeps this construction; the prior does not describe it. The
uniform is drawn for these terms too, so the positions in the stream do not
depend on the rule. The card stores `sign` and `youth` for every term.

**Additive basis $S$.** For every numeric feature of the selected terms,
built from its distinct values $v_1 < \dots < v_m$ on $R$, on the scale of
$t_j$, on the base interval $[t_j(v_1), t_j(v_m)]$ (arguments clamped to it):

- $m \le 12$ (`vehicle_power`): piecewise-linear
  B-splines with a knot at every value. On $R$ they are the indicators of the
  values, so they represent every function of the feature;
- $m > 12$: cubic B-splines with 5 interior knots (9 functions, 8 degrees of
  freedom next to the intercept). With $M$ the number of policies of $R$
  whose value lies strictly between $v_1$ and $v_m$, knot $r = 1..5$ is the
  smallest value among $v_2, \dots, v_{m-1}$ at which their cumulative count
  reaches $\lceil r M / 6 \rceil$, moved up to the next unused value where
  atoms make two knots coincide (and down where needed to leave room for the
  remaining knots).

A categorical feature of the terms enters by its one-hot columns without the
reference level, as in $X_\text{lin}$; $D_\text{cat}$ denotes these columns.
The design $[D_\text{cat}, S]$ (with the intercept of $\operatorname{res}$)
drops, for each numeric feature, the basis function with the largest column
sum (the functions of one feature sum to the intercept). Knots at distinct
data values make it full rank (Schoenberg–Whitney conditions). No column of a
feature outside the terms enters, and neither does $z_\text{nonlin}$.

**Projection** (D-016 as revised by D-063).

$$
z_\text{inter} = \operatorname{std}\,\operatorname{res}\Big(\sum_k \sigma_k\, \omega''_k\, \tilde p_k \,\Big|\, [D_\text{cat},\ S]\Big)
$$

- $z_\text{inter}$ is a function of the features of the terms alone
  (`InterComponent.features`). For a feature in no term, the
  ceteris-paribus effect on $\log\lambda$ is exactly its main effect
  (`World.main_effect`, §5.6), and the direction of §5.3 holds for the truth
  itself, for every policy. For a feature in a term, the interaction adds a
  part that depends on its partners in the term. Evaluating λ still checks
  every feature of the truth, also those that no component reads.
- $z_\text{inter}$ is orthogonal on $R$ to every additive function of its own
  features in the span of the design: every function of a categorical
  feature of a term, every function of `vehicle_power` if it is in a term,
  and the cubic splines of the other numeric features of the terms. It is not
  orthogonal to $X_\text{lin}$, $z_\text{lin}$ or $z_\text{nonlin}$: the
  features of the terms are correlated with the other features, and a cubic
  spline with five knots does not hold every function of an integer feature.
  The additive class of §8.7 therefore captures a little of $z_\text{inter}$
  (§5.6).

Before D-063 the products were residualised on $[X_\text{lin},
z_\text{nonlin}, S]$. That put a linear term in every design column into
$z_\text{inter}$, also for features in no term, so at level 2 the effect of
such a feature differed from its main effect and could reverse its direction
(at `dgp_seed` 17, `licence_years` raised $\log\lambda$ by 0.238 over 0–58
years against a main effect of −0.233; over `dgp_seed` 0–99, 19 of 217 pairs
of a world and a feature in no term were off by more than 0.2, now none, the
largest difference being $1.3 \times 10^{-15}$).

**Card.** `world["components"]["inter"]` holds `order`; `terms` (whitelist
position, factors, `weight`, `sign`, `youth`, categorical `scores`, the
`mean` and `sd` of $p_k$ and the `centre` and `scale` of
$\operatorname{sat}(\operatorname{std} p_k)$); `numeric` (the `centre` $c_j$
and `scale` $\sigma_j$ of every $t_j$); `fit` with `linear` (one coefficient
per column of $X_\text{lin}$) and `splines` (one per numeric feature of the
terms, each shifted to mean 0 on $R$); the `mean` and `sd` of the residual;
and the `condition` number of the design. Only the intercept and the level
columns of the categorical features of the terms may be non-zero in
`fit.linear`; `InterComponent` refuses any other non-zero coefficient, also
on load.

### 5.5 Linear predictor, intercept, counts

$$
\eta = \sum_{k:\, w_k > 0} \sqrt{w_k}\, z_k,
\qquad
\tilde\eta = \eta / \operatorname{sd}_R(\eta)
$$

On $R$ every component has mean 0 and sd 1, but the components are
correlated:

$$
\operatorname{Var}_R(\eta) = \sum_k w_k + 2 \sum_{k < l} \sqrt{w_k w_l}\,
\operatorname{corr}_R(z_k, z_l),
$$

not 1. $z_\text{lin}$ and $z_\text{nonlin}$ are strongly correlated (§5.3);
$z_\text{inter}$ is orthogonal only to the additive functions of its own
features (§5.4), and at the level-2 preset its correlations with
$z_\text{lin}$ and $z_\text{nonlin}$ are below 0.007 in absolute value
(`dgp_seed` 0–19). The weights are therefore nominal, not variance shares;
the measured shares are in `reference["shares"]` (§5.6). The division by
$\operatorname{sd}_R(\eta)$ makes the sd of $\log\lambda$ on $R$ equal to $s$
at every level; over `dgp_seed` 0–19, $\operatorname{sd}_R(\eta)$ is 1.136
[1.088, 1.185] at level 1 and 1.162 [1.132, 1.192] at level 2 (1 at level 0).

$$
\log \lambda_i = \beta_0 + s\, \tilde\eta_i,
\qquad
\beta_0 = \log(\texttt{target\_freq}) - \log \frac{\sum_{R} e\, \exp(s \tilde\eta)}{\sum_R e}
$$

so that the exposure-weighted mean of λ on $R$ equals `target_freq` (D-021),
up to a relative error of about $10^{-15}$. The logarithm of the sum is
computed with a shift by $\max_R s\tilde\eta$ to avoid overflow.

**Guards.** $\lambda = \max\big(\exp(\beta_0 + \operatorname{clip}(s
\tilde\eta, -300, 300)),\ \lambda_\text{min}\big)$ with $\lambda_\text{min}$
the smallest positive normal float64 (about $2.2 \times 10^{-308}$), so λ is
finite and positive for every valid policy and knob setting. The clip has not
been active on any reference sample (`reference["n_clipped"]` counts it); the
floor is reachable only for `target_freq` below about $10^{-170}$.

**Off the reference sample.** Saturation bounds every summand of `nonlin` and
every term of `inter`, but `lin` is linear in the $t_j$ and the additive fit
that the residualisation of `inter` subtracts is not bounded by the
saturation, so λ off $R$ can exceed its range on $R$. Measured at the
level-1 and level-2 presets over `dgp_seed`
0–19 on the corners of the box of valid feature values (every numeric
feature at an end of its range, every combination of categorical levels):

- level 1: the truth is additive and every main effect is largest at an end
  of its range, so the corners hold the largest λ of the box: at most 9.0 a
  year, 90 times `target_freq`, against at most 3.7 on $R$ (ratio of box to
  $R$ maximum 2.29 [1.96, 3.52]); $|z_\text{nonlin}| \le 6.9$ (6.5 on $R$),
  $|z_\text{lin}|$ up to 8.5 (5.0 on $R$);
- level 2: $|z_\text{inter}|$ reaches 15.2 at the corners against at most 8.2
  on $R$; the largest corner λ of a world has median 10.0 [2.4, 65.1]. In the
  world with `dgp_seed` 18 the policy with driver_age 90, licence_years 0,
  bonus_malus 230, vehicle_age 0, vehicle_power 15, density 30 000, brand B05,
  diesel and region R06 has $\lambda = 65.1$ a year, 651 times `target_freq`,
  against a maximum of 1.32 on $R$.

**Counts.**

$$
\Theta_i \sim \text{Gamma}(1/\varphi,\ \text{scale } \varphi) \ (\varphi > 0), \quad \Theta_i \equiv 1 \ (\varphi = 0);
\qquad
N_i \mid x_i, \Theta_i \sim \text{Poisson}(e_i \lambda_i \Theta_i)
$$

Θ comes from `frailty` (drawn only if $\varphi > 0$; a positive $\varphi$
below the smallest normal float is raised to it) and $N$ from `claims`, each
one vectorised draw of length $n$. An expected count $e\lambda\Theta$ above
$10^{18}$ raises `ValueError`. λ is not rounded before sampling (D-015);
`lambda_true` stores exactly the λ used. The oracle is $\lambda_i$, not
$\lambda_i \Theta_i$: Θ cannot be recovered from the features.

### 5.6 Reference sample

$R$ consists of $n_R = 200\,000$ policies drawn by the same feature and exposure
samplers as the portfolio, from the world streams `ref/<feature>`,
`ref/exposure/full` and `ref/exposure/partial`; noise features are not drawn.
$R$ is canonical (D-056): it is always drawn with $d = 1$ and
`full_year_share` 0.25 (`world.REFERENCE_DEPENDENCE`,
`world.REFERENCE_FULL_YEAR_SHARE`, the values of the level presets), whatever
the knobs of the task, so it depends on `dgp_seed` only
(`reference_sample(dgp_seed, *, n_ref)`). A task with another
`dependence_strength` or `full_year_share` has the same truth function; only
its portfolio differs, a covariate shift, and `target_freq` and $s$ then hold
exactly on $R$ and approximately on the portfolio. $n_R$ is part of the
definition of a world; a smaller $R$ (internal argument `n_ref` $\ge 1000$,
for tests only) is a prefix of a larger one. Components with zero weight are
not evaluated and their streams are not used (D-024).

The world stores summary statistics of $R$ in `world["reference"]`, in this
order: `n`, `total_exposure`, `mean_exposure`, `mean_lambda_weighted`,
`mean_lambda`, `sd_log_lambda`, `min_lambda`, `max_lambda`,
`lambda_quantiles`, `expected_claim_share`, `largest_policy_share`, `shares`,
`main_effects`, `n_clipped`.

- `shares`: shares of the variance of $\log\lambda$ (equivalently of η) on
  $R$, from two least-squares fits of η on $R$, each with an intercept.
  `linear` is the $R^2$ on $X_\text{lin}$ (§5.1). With *additive* the $R^2$
  on the design of the additive class of §8.7 built on $R$
  (`insbench.ceilings.additive_class_design`; not stored), `nonlinear` $=$
  additive $-$ `linear`, the part that an additive model holds and a linear
  one does not, and `interaction` $= 1 -$ additive, the part that no model of
  the additive class holds. They sum to 1 by definition. Without `inter` the
  truth is additive by construction, so additive is set to 1 and not computed
  (`interaction` is exactly 0; the class would miss at most about $10^{-5}$
  at level 1, from the density shape); the shares of levels 0 and 1 are those
  of the earlier definition. With `inter`, `interaction` $\le w_\text{inter} /
  \operatorname{Var}_R(\eta)$, because the additive class holds more than the
  span that $z_\text{inter}$ is orthogonal to. The additive fit solves the
  normal equations of the sparse design by a Cholesky factorisation with
  diagonal pivoting of the Gram matrix scaled to unit diagonal (LAPACK
  `dpstrf`, `RANK_TOLERANCE` as for the ceilings, §8.7) and evaluates the
  residual explicitly from the design; it adds about 0.12 s to building a
  level-2 world. At level 0 `linear` is 1 up to rounding. Measured values at
  the presets are in §7.
- `main_effects`: for each numeric feature, the `log_range` (largest minus
  smallest main effect between the 1 % and 99 % quantiles of the feature on
  $R$, `inverted_cdf`), and the values `argmin` and `argmax` where it is
  smallest and largest. It is evaluated on the distinct values of $R$ in that
  range for the integer features and on 201 geometrically spaced points for
  `density`. $\exp(\texttt{log\_range})$ is the relativity between the
  extremes.

The main effect of a numeric feature $j$ is its part of $\log\lambda$ from
`lin` and `nonlin`, up to a constant:

$$
\frac{s}{\operatorname{sd}_R(\eta)}\Big(\sqrt{w_\text{lin}}\, \beta^\text{lin}_j\, t_j
+ \sqrt{w_\text{nonlin}}\, \big[\text{the shape and step function of } j \text{ in } z_\text{nonlin}\big]\Big),
$$

with $\beta^\text{lin}_j$ the coefficient of $t_j$ when $z_\text{lin}$ is
written in the columns of $X_\text{lin}$. Interactions are not included.
`World.main_effect(feature, values)` evaluates it at raw values of the
feature (internal, for tests and diagnostics); it raises `ValueError` for a
feature that is not numeric, input that is not one-dimensional, or a value
that is not finite or lies outside the logical range. If $j$ is in no
interaction term of the world (always without `inter`), two policies that
differ only in feature $j$ differ by exactly this much in $\log\lambda$,
whatever their other features (§5.4). If $j$ is in a term, the interaction
adds a part that depends on its partners, and the ceteris-paribus effect of
$j$ can differ from its main effect in size and even in direction.

Building a world at a level preset takes under a second on one laptop core.

### 5.7 Knob validation (v0.1)

| Knob | Valid values |
| --- | --- |
| `target_freq` | $(0, 2]$ |
| `signal_strength` | $(0, 3]$ |
| `weights` | three numbers ≥ 0 whose sum is within $10^{-9}$ of 1; not rescaled; nominal (§5.5) |
| `n_interactions` | integer, 0 … 8 (order 2) or 0 … 4 (order 3); ≥ 1 if $w_\text{inter} > 0$ |
| `interaction_order` | 2 or 3 |
| `step_share` | $[0, 1]$ |
| `frailty_var` | $[0, 10]$ |
| `n_noise_features` | integer, 0 … 200 |
| `dependence_strength` | $[0, 1]$ (a per-feature coupling probability, §4) |
| `full_year_share` | $[0, 1]$ |
| `n_policies` | integer ≥ 1 |

Real-valued knobs accept Python and numpy integers and floats. Integer knobs
and `n_policies` also accept floats with an integral value (`1e6`). `bool`,
strings, NaN and infinities are rejected. A value of the wrong kind raises
`TypeError`; a value of the right kind outside its range raises `ValueError`.
Unknown keys raise `ValueError` naming the closest valid key; a knob from a
future version raises `NotImplementedError` whenever it is present (D-024).
The six severity knobs of v0.2 and their ranges are in §10.1.

## 6. Output tables (v0.1)

- `policies` = `Dataset.to_frame()`: `policy_id` (int64, 1…n), the features
  of §4 in the order of `portfolio.FEATURES`, `aux_01`…`aux_k`, `exposure`
  (float64), `claim_count` (int64), with a fresh `RangeIndex`.
- `truth` = `Task.truth(on)`: `policy_id` (int64) and `lambda_true` (float64),
  one row per policy of `on`, in its order. Never part of `X`. v0.2 adds
  `mu_true` and `pp_true`, and the claims table `Dataset.claims` (§10.5).

`Task.data` returns a new, independent `Dataset` on every access; nothing
done to it, to split parts or to the tables above changes the task.

### 6.1 Card

`Task.card()` returns a `Card` with the fields `schema_version`,
`insbench_version`, `numpy_version`, `level`, `n_policies`, `dgp_seed`,
`seed`, `knobs` (all resolved knobs), `feature_dag`, `world`
(`World.to_dict()`: `dgp_seed`, `n_ref`, `knobs`, `sd_eta`, `beta_0`,
`log_clip`, the parameters of each component (§5.2–5.4),
`linear_coefficients` (§8.4), `reference` (§5.6) and, since v0.2,
`severity` (§10.6)), `calibration`,
`data_license` and `disclaimer`.

`schema_version` (`card.SCHEMA_VERSION`, 1 in v0.1 and 2 since v0.2, §10.6;
D-060) is the first key of the
card's dict and JSON forms. It is raised whenever a key changes its meaning or
goes away. Version 1 is the first; it marks the layout of the revision of
2026-12-12 (`reference["shares"]` instead of the earlier `variance_shares`,
`main_effects`, the `sign` and `youth` of interaction terms), with the
`inter` section of §5.4: the keys `on_nonlin` and `nonlin_share` of the
first revised layout were removed before any release (D-063), so that layout
kept version 1. A card with another version is refused with `ValueError`, and so is
a dict or JSON form without the key (`Card.from_dict`, `Card.from_json`), so
a reader never misreads a key whose meaning changed; `str(card)` shows the
version.
Ceilings (§8.7) are not part of the card.

`calibration["targets"]`: `frequency` (`target_freq`), `sd_log_lambda`
($s$), `full_year_share` (v0.2 adds `severity` and `sd_log_mu`, §10.6).
They hold exactly on $R$. `calibration["achieved"]`,
on the portfolio: `n_claims`, `total_exposure` (years), `observed_frequency`
$\sum N / \sum e$, `expected_frequency` $\sum e\lambda / \sum e$,
`claim_share` (share of policies with $N \ge 1$), `sd_log_lambda`
(population sd over the policies), `oracle_gini` (§8.3), `mean_exposure`,
`full_year_share` (share with $e = 1$).

`data_license` is the SPDX identifier `CC0-1.0`. The JSON form
(`Card.to_json`) is strict (no NaN or infinity), ASCII, indented by 2, and
byte-identical for the same task on the same platform and numpy version;
floats round-trip exactly. `World.from_dict(card.world)` evaluates the same
λ; `make_task(card.level, n_policies=card.n_policies, dgp_seed=card.dgp_seed,
seed=card.seed, overrides=card.knobs)` regenerates the task with the same
version of insbench.

## 7. Levels 0–2

A level adds one kind of structure to the truth and is defined by criteria on
class ceilings (§8.7, §9; D-057); which baseline scores best is a result
reported by the benchmarks, not part of the level. Presets, tuned on
`dgp_seed` 0–99 against the criteria of §9 (D-023, D-053); `insbench.config`
is the only place where they live:

| Level | Name | $w$ (lin / nonlin / inter) | $s$ | $\varphi$ | `n_noise_features` | `n_interactions` | `step_share` | Structure (`list_levels()`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `glm` | 1 / 0 / 0 | 0.6 | 0.1 | 0 | 0 | 0 | log-linear: linear effects of the transformed numeric features and one-hot effects; a Poisson GLM on the linear design is correctly specified |
| 1 | `smooth` | 0.1 / 0.9 / 0 | 0.6 | 0.3 | 0 | 0 | 0 | smooth non-linear main effects: monotone and U-shaped shapes of the numeric features that the linear design cannot follow; additive, no interactions |
| 2 | `interactions` | 0.3 / 0.3 / 0.4 | 0.6 | 0.3 | 10 | 3 | 0.3 | interactions: pairwise interactions that no additive model can represent, monotone step functions and ten noise features |

All levels: `target_freq` 0.10, `interaction_order` 2, `dependence_strength`
1.0, `full_year_share` 0.25. Levels 3 (`geography`, v0.3: "high-cardinality
vehicle models and spatially correlated postcodes") and 4 (`real_life`, v0.4:
"level 3 plus a heavy severity tail, drift and data defects") are listed by
`list_levels()` and raise `NotImplementedError`.

**Measured shares** (`reference["shares"]`, §5.6; $n_R$ 200 000, `dgp_seed`
0–19, median [min, max]):

| Level | linear | nonlinear | interaction |
| --- | --- | --- | --- |
| 0 | 1 | 0 | 0 |
| 1 | 0.789 [0.697, 0.843] | 0.211 [0.157, 0.303] | 0 |
| 2 | 0.652 [0.628, 0.681] | 0.054 [0.041, 0.089] | 0.288 [0.271, 0.309] |

The nominal weights overstate the non-linear share: $w_\text{nonlin} = 0.9$
gives about 0.21 at level 1, because the monotone shapes are largely linear in
the transforms and $z_\text{lin}$ and $z_\text{nonlin}$ are correlated (§5.3).
Likewise $w_\text{inter} = 0.4$ gives about 0.29 at level 2:
$\operatorname{Var}_R(\eta)$ is about 1.35 there (§5.5), and the additive
class holds a little of $z_\text{inter}$ (§5.6).

**Main effects** (`reference["main_effects"]`, same worlds; `log_range`
median [min, max], relativity $\exp(\text{median})$ in brackets). Level 1:
`driver_age` 1.608 [1.327, 2.012] (×5.0), minimum at age 46.5 [38, 49];
`licence_years` 0.219 [0.138, 0.312] (×1.24); `bonus_malus` 0.701 [0.494,
1.002] (×2.0); `vehicle_age` 0.898 [0.601, 1.276] (×2.45); `vehicle_power`
0.258 [0.087, 0.410] (×1.29); `density` 0.770 [0.395, 1.435] (×2.2). Level 2
(medians): `driver_age` 0.762 (×2.1), minimum at 50 [41, 65];
`licence_years` 0.371 (×1.45); `bonus_malus` 0.787 (×2.2); `vehicle_age`
0.918 (×2.5); `vehicle_power` 0.440 (×1.55); `density` 0.632 (×1.9). At
level 2 these are the whole effects only for the features in no interaction
term of a world (§5.6).

The driver-age U of level 1 is deliberately exaggerated: over `dgp_seed`
0–99 the median relativity of age 20 to the minimum of the age curve is 4.9
(freMTPL2-like portfolios show 3–5), that of age 90 is 4.8 [2.9, 9.2] (real
portfolios show roughly 1.5–2 for the oldest drivers). This is the price of a
level whose non-linearity is measurable at 200 000 policies with monotone and
U-shaped main effects; it is a modelling choice, not a calibration claim.

**Tuning** (`benchmarks/score_table.py run … --levels 0 1 2 --first 0 --last
99 --seed 0 --ceilings-only`: 200 000 policies, `seed` 0,
`split("random", 0.2)`, ceilings on the test part of 40 000 policies). At the
presets above:

| Level | linear ceiling, median [min, max] | additive ceiling, min | additive − linear, median / min / 5 % quantile | 1 − additive, median / min | worlds failing §9 |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 (to rounding) | 1 (to rounding) | 0 | 0 | 0 / 100 |
| 1 | 0.8129 [0.7140, 0.8993] | 0.999983 | 0.187 / 0.101 / 0.120 | 0 | 0 / 100 |
| 2 | 0.7166 [0.6523, 0.7837] | 0.727113 | 0.063 / 0.038 / 0.046 | 0.221 / 0.170 | 0 / 100 |

Levels 0 and 2 kept their presets. Level 2, with the `inter` construction of
D-063, meets 1 − additive ≥ 0.08 with a wide margin (minimum 0.170 at
`dgp_seed` 74, 5 % quantile 0.181). At level 1 the binding criterion is
additive − linear ≥ 0.08. The first revised version (driver-age anchor
$e^{-(A-18)/10} + 0.8 \max(0, (A-50)/40)^2$, age weight Uniform(1, 3), rise
scaled to the sum of the increments) failed it in 23 of the 100 worlds
(median 0.105); the anchor of §5.3, the age weight Uniform(2, 3) and the
net-rise rule pass in all 100. A smaller $w_\text{lin}$ widens the margin too
(first version: median 0.123 at 0.05, 0.183 at 0), but $w_\text{lin} = 0$
removes every effect of `licence_years`, `vehicle_power`, `vehicle_brand`,
`fuel` and `region` at level 1, so that lever was not used. Over the worlds
the margin follows
the non-linear part of the driver-age valley that a straight line in age
cannot follow: its correlation with the measured non-linear share is 0.96 and
with the position of the age minimum −0.68 (a late minimum leaves most
policies on the falling branch, which a line follows).

## 8. Evaluation

`Task.evaluate(pred_rate, on=dataset)` checks that `dataset` belongs to the
task (every `policy_id` in $1..n$, exposure and claim counts equal to the
task's; `X` is not compared) and calls
`insbench.metrics.evaluate(pred_rate, lambda_true=..., exposure=...,
claim_count=...)`. `pred_rate` holds predicted annual frequencies
$\hat\lambda_i$, matched by position (a pandas index is ignored); it must be
one-dimensional, of a real dtype, of the length of the data, finite and
strictly positive. `lambda_true` and `exposure` must be finite and $> 0$,
`claim_count` non-negative integers of an integer dtype. A wrong kind raises
`TypeError`, a wrong value `ValueError`; values so extreme that a metric
over- or underflows float64 raise `ValueError`. Exposure is accounted for
inside. Severity and pure premium are evaluated by `Task.evaluate_severity`
and `Task.evaluate_pure_premium` (§10.7).

### 8.1 Expected excess deviance

$$
\Delta_i = 2 e_i\, h(\lambda_i, \hat\lambda_i),
\qquad
h(y, \mu) = y \log\frac{y}{\mu} - y + \mu,
\qquad
\text{Excess}(\hat\lambda) = \frac{\sum_i \Delta_i}{\sum_i e_i}
$$

$\Delta_i = \mathbb E\big[d(N_i, e_i\hat\lambda_i) - d(N_i, e_i\lambda_i) \,\big|\,
x_i\big]$, where $d$ is the Poisson unit deviance; this holds for any
distribution of $N_i$ with mean $e_i\lambda_i$, including the Θ mixture (the
Poisson deviance is a Bregman divergence). $\Delta_i \ge 0$, with equality iff
$\hat\lambda_i = \lambda_i$.

$h$ as written cancels catastrophically for $\mu$ close to $y$. With $r =
(\mu - y)/(\mu + y)$ and $\tau = r^2$, for $\tau \le 0.04$ (that is $\mu/y \in
[2/3, 3/2]$) it is evaluated as

$$
h(y, \mu) = 2 y \tau \Big[\frac{1}{1 - r} - r\, S(\tau)\Big],
\qquad
S(\tau) = \sum_{k \ge 0} \frac{\tau^k}{2k + 3}
$$

(11 terms), elsewhere as $(\mu - y) - y \log(\mu / y)$; $h(0, \mu) = \mu$. The
relative error is about $10^{-15}$ for every ratio, and Excess of the oracle
is exactly 0.

### 8.2 Score

$$
c^* = \frac{\sum_i e_i \lambda_i}{\sum_i e_i},
\qquad
\text{Score} = 1 - \frac{\text{Excess}(\hat\lambda)}{\text{Excess}(c^*)}
$$

$c^*$ minimises Excess over constants ($\partial_c \sum_i 2e_i(c - \lambda_i \log
c) = 0$); rounding is clipped so that $c^* \in [\min\lambda, \max\lambda]$.
Score is 1 for the oracle, 0 for $c^*$, slightly negative for the `Null`
baseline fitted on train (D-017), and unbounded below. It is undefined (NaN)
when $\text{Excess}(c^*) = 0$, that is when all $\lambda_i$ are equal
(including a one-policy dataset).

### 8.3 `Report`

Fields, in order (deviances per unit of exposure; v0.2 appends `target` and
`power`, §10.7):

| Field | Definition |
| --- | --- |
| `score` | §8.2 |
| `excess` | $\text{Excess}(\hat\lambda)$ |
| `best_constant_excess` | $\text{Excess}(c^*)$ |
| `best_constant` | $c^*$ |
| `observed_deviance` | $\sum_i d(N_i, e_i\hat\lambda_i) / \sum_i e_i$, with $0 \log 0 = 0$ |
| `oracle_observed_deviance` | the same with $\lambda_i$ |
| `gini` | Gini of the ranking by $\hat\lambda$ |
| `oracle_gini` | Gini of the ranking by λ |
| `gini_ratio` | `gini` / `oracle_gini` |
| `calibration` | `overall`, `by_decile`, `exposure_share`, `max_abs_log_ratio` |
| `n_policies`, `n_claims`, `total_exposure` | counts and $\sum e$ in years |

`Report.to_dict()` maps undefined (NaN) values to `null`.

**Gini.** The concentration curve of a ranking puts cumulative exposure on the
x-axis and cumulative $e_i\lambda_i$ on the y-axis, policies sorted by
decreasing ranking score; policies with equal scores form one linear segment.
Gini $= 2\int_0^1 (C(u) - u)\,du$. With exposure on the x-axis the curve
sorted by λ dominates every other curve, so the Gini of any ranking lies in
$[-\text{Gini}(\lambda), \text{Gini}(\lambda)]$ and `gini_ratio` $\le 1$; a
constant prediction has Gini 0 (D-019). `gini_ratio` is undefined (NaN) when
$\text{Gini}(\lambda) \le 0$, that is when all $\lambda_i$ are equal.

**Calibration.** A ratio is $\sum e\hat\lambda / \sum e\lambda$ over a set of
policies; `overall` is the ratio over all of them. With $W = \sum_i e_i$ and
$B_i$ the exposure of the policies with a strictly smaller prediction than
policy $i$, policy $i$ is in decile

$$
k_i = \#\{\, j \in 1..9 : (j/10 - 10^{-9})\, W \le B_i \,\} \in 0..9 .
$$

Policies with equal predictions are never split, so a decile can be empty.
`by_decile` holds the 10 ratios (NaN for an empty decile), `exposure_share`
the 10 exposure shares (sum 1, 0 for an empty decile), and
`max_abs_log_ratio` $= \max |\log \text{ratio}|$ over the non-empty deciles.

### 8.4 Coefficient recovery (baselines helper, level 0)

At level 0, $\eta = z_\text{lin}$, so the truth is log-linear in $X_\text{lin}$:

$$
\log\lambda = \alpha + \sum_j \beta_j t_j + \sum_v \sum_{l \ne \text{ref}_v} \delta_{v,l}\, \mathbb 1[x_v = l]
$$

with $k = s \sqrt{w_\text{lin}} / (\operatorname{sd}_R r_\text{lin} \cdot \operatorname{sd}_R \eta)$,
$\beta_j = k\, b_j / \sigma_j$,
$\delta_{v,l} = k(\gamma_{v,l} - \gamma_{v,\text{ref}_v})$,
$\alpha = \beta_0 + k\big(\sum_v \gamma_{v,\text{ref}_v} - \operatorname{mean}_R r_\text{lin} -
\sum_j b_j c_j / \sigma_j\big)$.
The card stores these 39 values as `world["linear_coefficients"]` for every
world. For $w_\text{lin} < 1$ the slopes and level effects are those of the
`lin` component alone (zero for $w_\text{lin} = 0$) and α is only the constant
of that decomposition. They are not the log-linear part of the truth
(`nonlin` has a linear part of its own, §5.3), and none of them is a quantity
a GLM estimates.

`coefficient_recovery(task, model=None, *, target="frequency")` (severity:
§10.8) refuses a task with $w_\text{lin} <
1$ (`ValueError`: its truth has terms outside the linear design, so the GLM's
coefficients have no true values to compare); by default it fits
`PoissonGLM` on the training part of `task.split()`. It reports per
coefficient the estimate, the robust standard
error, the true value, $z = (\text{estimate} - \text{true})/\text{SE}$ and
whether $|z| \le 2$; the share within 2 SE (a diagnostic); and the joint Wald
statistic $W = (\hat\beta - \beta)^\top \hat\Sigma^{-1} (\hat\beta - \beta)$
with p-value $\Pr(\chi^2_\text{df} > W)$ (D-018).

- Model columns outside $X_\text{lin}$ (the noise features) have true
  coefficient 0 and take part in the test.
- A coefficient is unidentified when its column has no training policies or
  when its training policies have no claims (§8.6). Its estimate is 0 and its
  covariance NaN; it is left out, and df is the number of identified
  coefficients.
- $\hat\Sigma$ is White's sandwich HC0, $\hat\Sigma = B M B$ with $B = (X^\top
  \operatorname{diag}(\hat\mu) X)^{-1}$ and $M = X^\top \operatorname{diag}((N -
  \hat\mu)^2) X$, no small-sample factor.

### 8.5 Monte Carlo check of the metric

For fixed λ̂ and λ, the mean over 1 000 simulated count vectors of
$\big[\sum_i d(N_i, e_i\hat\lambda_i) - \sum_i d(N_i, e_i\lambda_i)\big] / \sum_i e_i$
converges to Excess. The tests accept when the Monte Carlo mean is within 4
standard errors of Excess, for Poisson counts, gamma-mixed Poisson counts and
a non-Poisson two-point distribution with mean $e\lambda$.

### 8.6 Baselines

The baselines of v0.1 predict annual frequencies (the severity and
pure-premium baselines, and the `target` keyword of `Null` and `Oracle`, are
in §10.8); the Poisson regressions fit
$N \sim \text{Poisson}(e \exp(\text{design} \cdot \theta))$ by IRLS
(statsmodels, log link, offset $\log e$).

- **`Null`** (`target="frequency"`): the constant $\sum N / \sum e$ of the
  training data.
- **`Oracle`**: λ of the task, looked up by `policy_id`.
- **`PoissonGLM`**: the 39 columns of $X_\text{lin}$, then every other numeric
  column of `X` (the noise features) linearly. `area` is not used.
- **`PoissonGAM`**: an intercept; for each numeric feature a B-spline of
  $t_j$, for each other numeric column a B-spline of its values; one-hot
  columns of `vehicle_brand`, `fuel`, `region` without the first level; no
  `area`; unpenalised. Knot rule, from the training values of one variable
  only: the lower (upper) boundary knot is the smallest (largest) training
  value with at least $\lceil 0.01\, n \rceil$ policies at or below (above)
  it, and values are clamped to the boundaries at fit and predict time. With
  $u_0 < \dots < u_{D-1}$ the distinct clamped values, the at most 6 interior
  knots are the quantiles $j/7$, $j = 1..6$, of the training values in
  $[u_2, u_{D-3}]$ (smallest value whose cumulative share reaches the level),
  equal knots merged. Degree $\min(3, D - 1)$. Each spline drops its first
  basis function, so the design is full rank by construction
  (Schoenberg–Whitney). At level 1 the design has 83 columns, at level 2
  173 (it also splines the ten noise features).
- **`LightGBMPoisson`**: objective `poisson`, `init_score` $= \log e +
  \log(\sum N / \sum e)$ on the training data; `vehicle_brand`, `fuel`,
  `region` as LightGBM categorical features, `area` by its rank, numeric
  columns as they are. Fixed hyperparameters (D-044): `num_boost_round` 400,
  `learning_rate` 0.05, `num_leaves` 16, `min_data_in_leaf` 200,
  `min_sum_hessian_in_leaf` 5.0, `lambda_l2` 1.0, `feature_fraction` 0.8,
  `bagging_fraction` 0.8, `bagging_freq` 1, `max_bin` 255, `cat_smooth` 10.0,
  `cat_l2` 10.0, `min_data_per_group` 100, `seed` 0, `num_threads` 1,
  `deterministic` true, `force_row_wise` true.

**When the maximum-likelihood estimate does not exist** (GLM and GAM):

- a training set without claims, or with no more policies than estimable
  columns, is refused with `ValueError`;
- a column that is zero on every training policy, or a non-negative column
  (a categorical level, a B-spline basis function, a non-negative extra
  column) whose training policies have no claims, is not estimable: its
  coefficient is 0, its covariance row and column are NaN, the policies of its
  support are left out of the fit (the finite part of the extended
  maximum-likelihood estimate), and one `RuntimeWarning` names the columns;
- statsmodels' `PerfectSeparationWarning`, or a fitted training rate below
  $10^{-4}$ times $\sum N / \sum e$, gives a `RuntimeWarning` that the estimate
  may not exist and the predictions for those policies are unreliable;
- with more policies than columns but a rank-deficient design, statsmodels
  returns the minimum-norm solution and the whole covariance is NaN.

### 8.7 Class ceilings

The ceiling of a model class $C$ on a dataset $D$ is the largest Score that
any predictor in $C$ can reach on $D$ (D-057):

$$
\text{Ceiling}_D(C) = 1 - \frac{\min_{f \in C} \text{Excess}_D(f)}{\text{Excess}_D(c^*)}
$$

with Excess and $c^*$ of §8.1–8.2. It is an in-sample optimum: the best
member of the class is chosen on $D$ itself, from a class whose indicators
and knots also come from $D$; it is not what a model of the class reaches
with unlimited data. Every predictor of the class, fitted or not, has a Score
of at most its ceiling on $D$. A model of the class fitted on other data
stays below it by its estimation error, which shrinks with the training
size, plus its approximation error against the class, which does not (for
`PoissonGAM`, whose clamped splines have fixed knots: 0.001–0.011 at 200 000
policies). A model outside the class (a tree ensemble, or a GAM whose density
spline is not in the class) may exceed it. The in-sample optimum is
optimistic, more so on small datasets: at level 2 on the tuning worlds the
additive ceiling exceeds the Score of the additive class's best model fitted
on 200 000 policies by about 0.003 on a test part of 40 000 policies,
0.011–0.014 on 10 000 test policies ($n$ = 50 000) and 0.05–0.08 on 2 000
test policies ($n$ = 10 000). Learning curves (§9) are read with this.
Like Score, the ceilings are undefined (NaN) when $\text{Excess}_D(c^*) = 0$;
no projection is computed then, and both minimal excesses are 0.

`Task.ceilings(on=dataset)` returns a `Ceilings` (frozen dataclass:
`linear`, `additive`, `best_constant_excess`, `linear_excess`,
`additive_excess` per unit of exposure, `n_policies`; `to_dict()` maps NaN to
`null`). The dataset is checked as in `evaluate` (§8) and must not be empty;
the task's own features of its policies are used, not `on.X`.

**Classes**, on the features of the truth only (`area` and the noise
features belong to neither):

- `linear`: log-linear in the 39 columns of $X_\text{lin}$ (§5.1), the design
  of `PoissonGLM`. The level-0 truth lies in it, so its linear ceiling is 1.
- `additive`: an intercept; for each of `driver_age`, `licence_years`,
  `bonus_malus`, `vehicle_age`, `vehicle_power` an indicator of every distinct
  value present in $D$ except the reference, its most frequent value (the
  smallest on a tie); cubic B-splines of log density without the first basis
  function, with boundary knots at the smallest and largest value and 20
  interior knots at the quantiles $j/21$, $j = 1..20$, of the policies' log
  density (smallest value whose share of policies at or below it reaches the
  level, found by integer arithmetic so that the row order does not matter;
  equal knots merged, knots at the ends dropped); one-hot `vehicle_brand`,
  `fuel` and `region` over the levels present in $D$, without the first
  present level in the order of the category list. About 275 columns on
  40 000 policies, 283 on 200 000.
- The linear class lies in the additive one: indicators span every function
  of an integer feature, and cubic B-splines reproduce linear functions of
  log density. So additive ≥ linear up to rounding.
- At `interaction_order` 2 the truth is a sum of functions of pairs of
  features, so a pairwise class would have ceiling 1 by construction; it is
  not computed.

**Meaning.** additive − linear is the share of the attainable Score (the
oracle's 1) that needs non-linear main effects. 1 − additive is the share
that only interactions carry: no additive model reaches it on $D$, up to the
little that the 20-knot density spline misses. The step functions of
`vehicle_age` and `bonus_malus` are functions of integer features and lie in
the additive class. At level 1 the additive ceiling misses only what the density spline
cannot follow (at most $1.7 \times 10^{-5}$ on the tuning worlds, §7).

**Minimiser.** For a class $\{\exp(B\theta)\}$ with design $B$, the
minimiser of Excess is the Kullback–Leibler projection of λ on the class:
$\theta$ minimises $\sum_i e_i(\mu_i - \lambda_i \log\mu_i)$ with $\mu =
\exp(B\theta)$. The objective is strictly convex in $B\theta$ and coercive
because every $\lambda_i > 0$, so the projection exists and is unique.

- *Rank.* Columns that are zero on every policy (levels absent from $D$) or
  exact linear combinations of others (indicators of rare values held by the
  same policies: about 8 of 275 additive columns on 40 000 policies) are
  dropped once. A Cholesky factorisation with diagonal pivoting (LAPACK
  `dpstrf`) of the exposure-weighted Gram matrix $B^\top \operatorname{diag}(e)
  B$, scaled to unit diagonal, keeps the columns whose pivot is at least
  `RANK_TOLERANCE` $= 10^{-10}$. Dropping them does not change the class. On
  test parts of 80 to 200 000 policies (level 2, `dgp_seed` 0–4) the null
  directions have eigenvalues of at most $4 \times 10^{-15}$ in absolute
  value and the smallest kept pivot is $6.5 \times 10^{-5}$.
- *Start:* the exposure-weighted least-squares fit of $\log\lambda$, exact
  when the truth lies in the class.
- *Newton's method* with step halving: each step is solved by Cholesky after
  unit-diagonal scaling; a step size is accepted when the objective does not
  increase (the change is summed term by term with `expm1`), trying 1, 1/2,
  …, $2^{-59}$. The iteration stops when the full Newton step changes
  $\log\mu$ by less than `STEP_TOLERANCE` $= 10^{-10}$ on every policy,
  after applying that step, and raises `RuntimeError` if this does not happen
  within `MAX_ITERATIONS` $= 100$ iterations (or no step size is accepted).
  The test is on the linear predictor, not on the coefficients, so it does
  not depend on the scale of the columns: a column with tiny entries has a
  coefficient that rounding cannot pin down, while its contribution to
  $\log\mu$ is settled. Levels 0–2 need a handful of iterations (one or two
  at level 0, where the start is the truth up to rounding; up to 6 at
  level 2).
- Excess is stationary at the minimiser, so the tolerance enters the
  ceilings only to second order; permuting the policies changes them by at
  most $2 \times 10^{-16}$.

Ceilings are diagnostics computed from the truth, not generated data: they
are not part of the card and not covered by the golden tests. They are
deterministic (the sparse products are scipy's single-threaded routines; only
the Cholesky factorisations of the small Gram matrices go through LAPACK).
Cost on one laptop core at level 2: about 0.15 s for 40 000 policies, 0.75 s
for 200 000 and 4.5 s, with about 0.8 GB above the task, for 1 000 000.

## 9. Acceptance protocol for v0.1

The levels are accepted on class ceilings (§8.7), not on the ranking of the
baselines (D-057).

- **Data:** `n_policies` 200 000, `seed` = `dgp_seed`,
  `split("random", test_size=0.2)`; ceilings (§8.7) and Scores on the test
  part (40 000 policies). Sample streams depend on `seed` alone (§2), so
  worlds with the same `seed` share their portfolio: with `seed` 0 every
  tuning world had the same policies and exposures. With `seed` = `dgp_seed`
  the acceptance worlds share no sample-side noise with each other or with the
  tuning worlds (D-058).
- **Worlds:** presets are tuned on `dgp_seed` 0–99 with `seed` 0 (§7); the
  criteria are checked on `dgp_seed` 1000–1019, which are not used while
  tuning (D-023).
- **Level 0**, in each world: linear ceiling ≥ 1 − 10⁻⁶ (the truth lies in
  the linear class, so it is its own projection; the ceiling falls short only
  if level 0 is not log-linear); `PoissonGLM` Score ≥ 0.95 (expected about
  0.99, below); coefficient recovery: Wald p ≥ 0.001 (D-018).
- **Level 1**, in each world: additive ceiling ≥ 0.98 (the truth is
  additive; the class misses only what the 20-knot density spline cannot
  follow, at most $1.7 \times 10^{-5}$ on the tuning worlds) and additive −
  linear ≥ 0.08 (the smooth shapes carry at least 0.08 of the attainable
  Score beyond the linear design).
- **Level 2**, in each world: 1 − additive ≥ 0.08 (interactions carry at
  least 0.08 of the attainable Score).
- **Margin 0.08:** at level 1 about four times the estimation cost of the
  83-parameter `PoissonGAM` at this size: a summed test Excess of about $p/4
  \approx 21$ against a summed Excess($c^*$) of about 1 000 (below), about
  0.02 of the Score. The structure the level adds is then well above what
  fitting a flexible model costs. At level 2 the `PoissonGAM` has 173
  columns (it also splines the ten noise features) and costs about 0.05 of
  the Score, so 0.08 is only about 1.6 times its cost there; the level-2
  criterion states that interactions carry a visible share of the attainable
  Score, and the preset is far above it (1 − additive at least 0.170 on the
  tuning worlds, §7).
- **Frequency:** on 1 000 000 policies (`dgp_seed` 1000, `seed` 1000, levels
  0–2) ΣN / Σe is within ±2 % of `target_freq`.

**Baselines.** Which baseline scores best is a reported result, not a
criterion: a level certifies structure in the truth, not the ranking of three
fixed model configurations at one sample size. `benchmarks/score_table.py`
gives, per level and world, the Scores of the baselines and both ceilings
with the data protocol above (`--seed`, default `seed` = `dgp_seed`;
`--ceilings-only` fits no model and is used for tuning), and
`benchmarks/learning_curves.py` the Scores of `PoissonGLM`, `PoissonGAM` and
`LightGBMPoisson` for `n_policies` 10 000, 25 000, 50 000, 100 000 and
200 000 (split 0.2), with the ceilings of each test part (optimistic on
small test parts, §8.7). Score depends on the sample size, the frequency and
the signal strength, so it is not comparable across levels or sample sizes. Between training draws at 200 000 policies the
Score of a model has a standard deviation of about 0.01, so differences of
about 0.02 on one seed are noise.

The protocol is implemented by `tests/test_acceptance.py` (marked slow; run
with `pytest --runslow`). For §9 the only model it fits is `PoissonGLM` at
level 0 (v0.2 adds `GammaGLM`, §10.10);
`Null` and `Oracle` are scored at every level as a check of the split and the
evaluation, and a failure prints the whole per-world table of its level. On a
laptop with two BLAS threads the v0.1 module took about 40 s (with v0.2,
about 75 s) and about 1.2 GB
peak memory (measured on tuning worlds: per world about 0.8 s at level 0,
0.35 s at level 1 and 0.6 s at level 2; 0.3–0.8 s per level for the
frequency check); the whole `pytest --runslow` takes about 6 min with
v0.2.
`benchmarks/generation.py` checks the performance criterion of the overview
(1 000 000 policies).

**Results** (acceptance run of v0.1):

Twenty acceptance worlds (`dgp_seed` 1000–1019, `seed` = `dgp_seed`, 200 000
policies, ceilings and Scores on the 40 000-policy test part); median [min,
max]:

| Level | Linear ceiling | Additive ceiling | Criterion value (median / min) | Worlds meeting all criteria |
|---|---|---|---|---|
| 0 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | `PoissonGLM` Score min 0.9848; Wald p min 0.196 | 20 / 20 |
| 1 | 0.8376 [0.7287, 0.8976] | 1.000000 [0.999983, 1.000000] | additive − linear 0.1624 / 0.1024 | 20 / 20 |
| 2 | 0.6923 [0.6330, 0.7566] | 0.7642 [0.7256, 0.8095] | 1 − additive 0.2358 / 0.1905 | 20 / 20 |

Scores of the baselines in the same worlds (a result, not a criterion; median
[min, max], `benchmarks/score_table.py`): level 0 `PoissonGLM` 0.989 [0.985,
0.995], `PoissonGAM` 0.975, `LightGBMPoisson` 0.931; level 1 0.830 [0.718,
0.887], 0.980 [0.946, 0.985], 0.949; level 2 0.678, 0.700, 0.892 [0.848,
0.922]. The highest Score in every world: the GLM at level 0, the GAM at
level 1, LightGBM at level 2.

Frequency on 1 000 000 policies (`dgp_seed` 1000, `seed` 1000): ΣN/Σe =
0.1002 (+0.23 %), 0.0998 (−0.22 %) and 0.1003 (+0.32 %) at levels 0, 1 and 2,
within ±2 % of `target_freq` 0.10.

Run of 2026-12-12 at commit 3f1a7fd (macOS laptop, two BLAS threads):
`pytest tests/test_acceptance.py --runslow`, 12 passed in 40.5 s, peak RSS
1.18 GB.

**Feasibility estimates.** For log-normal λ with log-sd $s$, Excess($c^*$) per
unit exposure ≈ $\mathbb E[\lambda]\, s^2 = 0.1 \cdot 0.36 = 0.036$ at every
level ($s = 0.6$). The generated λ has a heavier right tail; on the test part
at `dgp_seed` 0 (`seed` 0) the values are 0.044 (level 0), 0.059 (level 1)
and 0.043 (level 2). With 40 000 test policies (Σe ≈ 22 000) the summed
Excess($c^*$) is about 1 000 (1 300 at level 1 in that world). A correctly
specified model with $p$ parameters fitted on 160 000 policies has an expected
summed test Excess of about $p \cdot n_\text{test}/n_\text{train} = p/4$: about
10 for the GLM at level 0 ($p = 39$, Score ≈ 0.99) and about 21 for the GAM
($p = 83$ at level 1), about 0.02 of the Score before its approximation
error; at level 2 ($p = 173$) about 43, about 0.05 of the Score. The
relative sd of ΣN/Σe on 1 M policies is about 0.5 % (Poisson and
Θ noise, plus about 0.15 % from the finite reference sample), so ±2 % is a
4-sigma band.

## 10. Severity and pure premium (v0.2)

This section is the specification of v0.2. It extends §2–§9 and overrides them
where they disagree; §9-style acceptance for v0.2 is §10.10. Owner decisions
of 2026-12-12: the default target mean severity is 2 000 (provisional, no
source; calibration.md), severity and pure-premium evaluation are separate
methods of `Task`, and the true severity is built like the true frequency
with density reversed (D-064, D-065, D-069; the other design decisions of
the stage are D-066 to D-068 and D-070 to D-083).

### 10.1 Knobs (v0.2)

Six knobs are appended to `KNOB_NAMES`, in this order, after
`full_year_share`. Their defaults are the same at levels 0, 1 and 2.

| Knob | Default | Valid values | Meaning |
| --- | --- | --- | --- |
| `target_sev` | 2000.0 | $[10^{-6}, 10^{9}]$ | claim-weighted mean of `mu_true` on $R$ (§10.3) |
| `sev_signal_strength` | 0.3 | $(0, 3]$ | $s_\text{sev}$: sd of $\log\mu$ on $R$ |
| `severity_family` | `"gamma"` | `"gamma"` or `"lognormal"` | body of the claim-size distribution (§10.4) |
| `tail_prob` | 0.0 | $[0, 0.5]$ | probability $p$ of the Pareto tail; 0 switches it off |
| `tail_alpha` | 2.5 | $(1, 20]$ | Pareto index $\alpha$ |
| `freq_sev_dependence` | 0.0 | $[-1, 1]$ and, if $\varphi > 0$, $\rho > -1/(2\varphi)$ | $\rho$: amounts scale with $\Theta^\rho$ (§10.4) |

`severity_family` accepts `str` only (a `numpy.str_` is a `str`), exactly
`"gamma"` or `"lognormal"`; anything else raises `TypeError` (wrong kind) or
`ValueError` (unknown name, naming the closest valid one). The other five
follow §5.7. The cross-constraint on $\rho$ makes $\operatorname{Var}
\Theta^\rho$ finite, so the mean severity of a portfolio converges at the
usual rate; with $\varphi = 0$, $\rho$ has no effect but is still validated
against $[-1, 1]$. The four knobs of the overview (`severity_family`,
`tail_prob`, `tail_alpha`, `freq_sev_dependence`) leave `FUTURE_KNOBS`;
`target_sev` and `sev_signal_strength` are new (D-064). `tail_alpha` is used
only when `tail_prob` > 0 but is always validated and recorded.

Body constants (not knobs, provisional; calibration.md): gamma shape
$\kappa = 1$ (`GAMMA_SHAPE`) and lognormal $\sigma = \sqrt{\log 2} \approx
0.8326$ (`LOGNORMAL_SIGMA`). Both bodies have mean 1 and coefficient of
variation 1, so `severity_family` changes the shape of the body, not its
first two moments (D-066).

### 10.2 Streams (v0.2)

New roots, appended to `insbench.rng.STREAMS`:

| Stream | Domain | Draws, in order | Used for |
| --- | --- | --- | --- |
| `sev_lin/<feature>` | world | as `lin/<feature>` | $z^\text{sev}_\text{lin}$ |
| `sev_nonlin/<feature>`, `sev_nonlin/steps_<feature>` | world | as `nonlin/...` | $z^\text{sev}_\text{nonlin}$ |
| `sev_inter/pairs` or `sev_inter/triples`, `sev_inter/term_<kk>` | world | as `inter/...` | $z^\text{sev}_\text{inter}$ |
| `amounts` | sample | 1 `integers(0, 2**52)` per claim | claim sizes (§10.4) |

The `frailty` draw is unchanged and shared: $\Theta$ drives both the counts
and the amounts. No existing stream gains or loses a draw, so the features,
exposure, $\lambda$, counts and split are identical to v0.1 for every value
of the six new knobs (invariant 2; acceptance in §10.10). `amounts` is one
vectorised draw of length $M = \sum_i N_i$; the claims of the first $m$
policies are the first $\sum_{i \le m} N_i$ rows, so the claims table is
prefix-stable like everything else (§2). A component with zero weight creates
none of its `sev_*` streams (D-024).

### 10.3 True severity

The severity world reuses the component code of §5.2–5.4 with the level's
`weights`, `step_share`, `n_interactions` and `interaction_order`, but its own
world streams (§10.2) and the **severity directions**: those of the
frequency except `density`, which lowers severity (D-065):

| Feature | Frequency direction | Severity direction |
| --- | --- | --- |
| `driver_age` | valley | valley |
| `licence_years` | non-increasing | non-increasing |
| `bonus_malus` | non-decreasing | non-decreasing |
| `vehicle_age` | non-increasing | non-increasing |
| `vehicle_power` | non-decreasing | non-decreasing |
| `density` | non-decreasing | **non-increasing** |

Concretely, for severity: the linear sign of `density` is −1 (§5.2), the
smooth shape of `density` is `"decreasing"` with the anchor $+e^{-t/3}$ (the
frequency anchor negated, §5.3), and everything else in §5.2–5.4 is as for the
frequency (same anchors, saturation, step features, interaction whitelist,
random signs, the young-driver/power prior of D-054, the residualisation of
D-063). The construction for the frequency must stay bit-identical.

$$
\eta^\text{sev} = \sum_{k:\, w_k > 0} \sqrt{w_k}\, z^\text{sev}_k,
\qquad
\tilde\eta^\text{sev} = \eta^\text{sev} / \operatorname{sd}_R(\eta^\text{sev}),
\qquad
\log \mu^0_i = \gamma_0 + s_\text{sev}\, \tilde\eta^\text{sev}_i
$$

with the guards of §5.5 (clip of $s_\text{sev}\tilde\eta^\text{sev}$ to
$[-300, 300]$, floor at the smallest normal float). With $\varphi$ the
frailty variance as used by the counts (§5.5, a positive subnormal raised to
the smallest normal float):

$$
\texttt{mu\_true}_i = \mu^0_i\,(1 + \rho\varphi),
\qquad
\texttt{pp\_true}_i = \lambda_i\, \texttt{mu\_true}_i,
$$

$$
\gamma_0 = \log(\texttt{target\_sev}) - \log(1 + \rho\varphi)
- \log \frac{\sum_R e\lambda\, \exp(s_\text{sev}\tilde\eta^\text{sev})}{\sum_R e\lambda}
$$

(log-sum-exp with a shift, as for $\beta_0$), so the claim-weighted mean of
`mu_true` on $R$, $\sum_R e\lambda\,\texttt{mu\_true} / \sum_R e\lambda$,
equals `target_sev`, and the exposure-weighted mean of `pp_true` on $R$
equals `target_freq` × `target_sev`, both up to rounding. `mu_true` is what a
severity model fitted on claims estimates (§10.4); $1 + \rho\varphi > 0$ by
the cross-constraint.

**Reference statistics** (`severity.reference`, on $R$): `mean_mu_weighted`
(= `target_sev`), `mean_mu`, `sd_log_mu` (= $s_\text{sev}$), `min_mu`,
`max_mu`, `mu_quantiles` (1, 25, 50, 75, 99 %), `mean_pp_weighted`
(exposure-weighted mean of `pp_true`), `corr_log_lambda_log_mu` (Pearson
correlation of $\log\lambda$ and $\log\mu$ over $R$), `shares` and
`main_effects` (as in §5.6, for $\log\mu$; the main effects have the severity
directions of the table above), `n_clipped`.

**Linear coefficients.** As §8.4 for the severity: the coefficients of
$\log\texttt{mu\_true}$ in the 39 columns of $X_\text{lin}$ (intercept
$\gamma_0 + \log(1 + \rho\varphi)$ plus the intercept and slopes of the
standardised `sev_lin` component scaled by $s_\text{sev}\sqrt{w_\text{lin}} /
\operatorname{sd}_R(\eta^\text{sev})$). At level 0 they are exactly the
truth; elsewhere they describe only the `sev_lin` part.

### 10.4 Claim amounts

Claims of policy $i$ are numbered $j = 1..N_i$; the claims table lists them in
policy order, then $j$, with `claim_id` $= 1..M$. For claim $m$ the `amounts`
stream gives $K_m$ uniform on $\{0, \dots, 2^{52} - 1\}$ and

$$
u_m = (K_m + \tfrac12)\, 2^{-52} \in [2^{-53},\ 1 - 2^{-53}],
$$

exactly (IEEE), strictly inside $(0, 1)$. Each amount is a deterministic
function of its $u$ (inverse CDF), of its policy's $\mu^0$ and of its
policy's $\Theta$.

**Body** $B$ (mean 1): quantile function $Q_B(u) = P^{-1}(\kappa, u)/\kappa$
for the gamma body (`scipy.special.gammaincinv`) and $Q_B(u) =
\exp(\sigma\,\Phi^{-1}(u) - \sigma^2/2)$ for the lognormal body
(`scipy.special.ndtri`).

**Spliced tail** (D-067). With $p$ = `tail_prob` > 0 the body above its
$(1 - p)$ quantile is replaced by a Pareto tail of index $\alpha$ starting
there:

$$
x_m = Q_B(1 - p),
\qquad
Y'(u) =
\begin{cases}
Q_B(u), & u < 1 - p \text{ or } p = 0,\\
x_m \big((1 - u)/p\big)^{-1/\alpha}, & u \ge 1 - p,
\end{cases}
$$

a mixture of the body truncated below $x_m$ (probability $1 - p$) and a
Pareto($x_m$, $\alpha$) (probability $p$), continuous at $x_m$. In floating
point the tail is chosen by the exact comparison $1 - u \le p$ ($1 - u$ is
exact for every $u_m$), and $x_m$ is computed from $p$ with the complementary
inverse functions ($P^{-1}(\kappa, 1 - p)$ as `gammainccinv(kappa, p)`,
$\Phi^{-1}(1 - p)$ as $-\Phi^{-1}(p)$), accurate also for $p < 2^{-53}$ where
$1 - p$ rounds to 1.

**Normaliser.** The amounts are drawn from the $2^{52}$ equally likely
values $u_m$, whose smallest $1 - u$ is $2^{-53}$, so the Pareto tail beyond
it is never sampled, and the mean of $Y'$ over the keys falls short of the
continuous mean $\operatorname{PE}(x_m) + p\,\alpha x_m/(\alpha - 1)$: by
less than $6 \times 10^{-9}$ (relative) for $\alpha \ge 2$, but by about
3 % at $\alpha = 1.1$ and two thirds at $\alpha = 1.01$. The normaliser $m$ is therefore the mean of $Y'$ over the
keys, the distribution that is sampled. With $h = 2^{-52}$, $s = 1/\alpha$
and

$$
n_t = \#\{j \ge 0 : (j + \tfrac12)\, h \le p\} = \lfloor p/h + \tfrac12 \rfloor
$$

tail keys (computed in exact arithmetic; their $1 - u$ are $(j + \frac12)\,
h$, $j < n_t$, and $n_t \le 2^{51}$),

$$
m = \operatorname{PE}(x_m) + (p - n_t h)\, x_m + x_m\, h^{1-s} p^{s}\, S_s(n_t),
\qquad
S_s(n) = \sum_{j=0}^{n-1} (j + \tfrac12)^{-s},
$$

$$
\operatorname{PE}(x) = \mathbb E[B\,\mathbf 1\{B < x\}] =
\begin{cases}
P(\kappa + 1, \kappa x) & \text{gamma},\\
\Phi\big((\log x - \sigma^2/2)/\sigma\big) & \text{lognormal},
\end{cases}
$$

($P$ = `scipy.special.gammainc`, $\Phi$ = `scipy.special.ndtr`), with $m = 1$
when $p = 0$. The first two terms are the mean of the body keys, the cells
covering $[0, 1 - n_t h]$: the body integral with a first-order correction
for the cell edge, which lies within $h/2$ of $1 - p$. The third is the exact
mean of the tail keys, $h \sum_{j < n_t} x_m \big((j + \frac12) h /
p\big)^{-s}$. $S_s(n)$ is summed directly for $n \le 64$; beyond, the first
64 terms are summed and the rest is given by the midpoint Euler–Maclaurin
formula with $f(x) = x^{-s}$ and $a = 64$,

$$
\sum_{j=a}^{n-1} f(j + \tfrac12) = \int_a^n f(x)\,dx + \sum_{k=1}^{4}
\frac{B_{2k}(\frac12)}{(2k)!} \big[f^{(2k-1)}(n) - f^{(2k-1)}(a)\big] + R,
$$

with $B_2(\frac12) = -\frac1{12}$, $B_4(\frac12) = \frac7{240}$,
$B_6(\frac12) = -\frac{31}{1344}$, $B_8(\frac12) = \frac{127}{3840}$ and
$f^{(k)}(x) = (-1)^k (s)_k\, x^{-s-k}$ (rising factorial). The integral is
evaluated as $a^{1-s} \operatorname{expm1}\big((1-s)\log(n/a)\big)/(1-s)$
when $(1-s)\log(n/a) \le 1$, which stays accurate as $s \to 1$, and as
$(n^{1-s} - a^{1-s})/(1-s)$ otherwise. Since $f^{(10)} > 0$, $|R| \le
(|B_{10}(\frac12)| + |B_{10}|)/10! \cdot (s)_9\, a^{-s-9} < 10^{-18}$, against
$S_s(n) > 1$; with rounding, $S_s$ is accurate to a few units in the last
place. The mean of $Y = Y'/m$ over the $2^{52}$ keys is then 1 within the
bound $1.5 \times 10^{-14}$ for every valid $p$ and $\alpha$ (the grid error
of the body, plus a few ulps of rounding). Measured, the deviation is at most
$5.8 \times 10^{-15}$, the grid error of the lognormal body at $p = 0$ (where
$m = 1$ exactly) and as $p \to 0$, and about $10^{-15}$ at most for the gamma
body ($-7.7 \times 10^{-17}$ at $p = 0$). So the expected amount is
`mu_true` for every $\alpha > 1$ (D-067).

The continuous $Y$ has finite variance iff $p = 0$ or $\alpha > 2$. At $p$ =
0.05, $\alpha$ = 2.5 the coefficient of variation of $Y$ is 1.44 (gamma) and
1.34 (lognormal); at $\alpha$ = 2.2, 2.07 and 1.94 (continuous; over the keys,
which miss 4.1 % of the tail's second moment there, 2.02 and 1.90).

**Dependence** (D-068). For $\varphi > 0$ and $\rho \ne 0$,

$$
g_i = \Theta_i^{\rho} / \mathbb E[\Theta^\rho],
\qquad
\mathbb E[\Theta^\rho] = \varphi^\rho\, \frac{\Gamma(1/\varphi + \rho)}{\Gamma(1/\varphi)},
$$

otherwise $g_i = 1$ exactly. $\mathbb E[\Theta^\rho]$ must be accurate to a
relative $10^{-13}$ for every valid $(\varphi, \rho)$, also for tiny
$\varphi$ where a difference of `gammaln` values cancels (use the Stirling
series of $\log\Gamma(a+\rho) - \log\Gamma(a) - \rho\log a$ there, D-074;
`scipy.special.poch` is not accurate enough).

$$
\texttt{amount}_{ij} = \mu^0_i \; Y(u_{ij}) \; g_i .
$$

Given $x_i$, claims arrive at rate $e_i\lambda_i\Theta_i$, so the
claim-weighted mean of $g$ is $\mathbb E[\Theta^{1+\rho}] / \mathbb
E[\Theta^\rho] = 1 + \rho\varphi$ for gamma $\Theta$, and

$$
\mathbb E\Big[\sum_j \texttt{amount}_{ij} \,\Big|\, x_i\Big] = e_i\,\texttt{pp\_true}_i,
\qquad
\mathbb E\Big[\sum_j \texttt{amount}_{ij} \,\Big|\, x_i\Big] \Big/ \mathbb E[N_i \mid x_i] = \texttt{mu\_true}_i .
$$

Every amount is finite and strictly positive for valid knobs; a non-finite
or zero amount raises `ValueError` (not reachable with the knob ranges
above). With $\rho > 0$ policies with more claims have larger claims, as a
shared risk factor would give; with $\rho < 0$ the reverse.

### 10.5 Output tables (v0.2)

Decisions on the details: D-078.

- `Dataset.claims`: a `DataFrame` with `policy_id` (int64), `claim_id`
  (int64) and `amount` (float64), a fresh `RangeIndex`, one row per claim of
  the dataset's policies, in the order of the dataset's policies and, within
  a policy, of `claim_id`. `Task.data` and both parts of `Task.split` carry
  their claims; `claim_id` is the task-wide number. When `claims` is not
  `None`, `Dataset` validates it: exactly these three columns (in any order),
  integer `policy_id` and `claim_id`, unique `policy_id` of the dataset (a
  resample with repeated policies cannot carry claims: pass `claims=None`;
  evaluation uses the task's own claims anyway), unique `claim_id`, every
  `policy_id` among the dataset's, the number of rows per policy equal to its
  `claim_count`, every amount finite and $> 0$; an empty frame is accepted
  whatever the dtypes of its columns. The stored frame is a copy with these
  dtypes and columns in this order; rows keep the given order, which for the
  datasets of a task is the order above. `Dataset` equality compares
  `claims` too, row by row (already so in v0.1).
- `Task.truth(on)`: `policy_id`, `lambda_true`, `mu_true`, `pp_true`
  (float64).
- `Dataset.to_frame()` is unchanged (the policies table).

### 10.6 Card (schema version 2)

`card.SCHEMA_VERSION` becomes 2 (keys change: new knobs, `world["severity"]`).
`world["severity"]` = `SeverityWorld.to_dict()`: `components` (`lin`,
`nonlin`, `inter`: `None` for a zero weight, otherwise the component's
description with `"target": "severity"`),
`sd_eta`, `gamma_0`, `log_clip`, the body constants (`gamma_shape`,
`lognormal_sigma`), the tail threshold $x_m$ (`tail_threshold`, `null` when
$p = 0$), the normaliser $m$ (`tail_normaliser`), $\mathbb E[\Theta^\rho]$
(`theta_moment`), $1 + \rho\varphi$ (`dependence_factor`),
`linear_coefficients` and `reference` (§10.3). `World.from_dict` rebuilds
`mu_true` exactly like `lambda_true`. `Card.linear_coefficients` stays the
property of v0.1 (the frequency); the new property
`Card.severity_linear_coefficients` returns
`world["severity"]["linear_coefficients"]` with the same keys. A card of
schema version 1 is refused with a message that says how to regenerate it.

`calibration["targets"]` gains `severity` (`target_sev`) and `sd_log_mu`
($s_\text{sev}$). `calibration["achieved"]` gains `total_amount`,
`observed_severity` ($\sum \texttt{amount} / \sum N$; `null` without claims),
`expected_severity` ($\sum e\lambda\,\texttt{mu\_true} / \sum e\lambda$),
`observed_pure_premium` ($\sum \texttt{amount} / \sum e$),
`expected_pure_premium` ($\sum e\,\texttt{pp\_true} / \sum e$), `sd_log_mu`
and `largest_claim_share` (largest amount over the total amount; `null`
without claims).

### 10.7 Evaluation of severity and pure premium

Decisions: D-069 (owner-approved API and weights) and D-076 (implementation).

Every target is scored by a Tweedie deviance, which is a Bregman divergence;
with weight $w_i$, truth $t_i$ and prediction $\hat t_i$:

| Target | Method | $t$ | $\hat t$ | $w$ | Tweedie power |
| --- | --- | --- | --- | --- | --- |
| frequency | `Task.evaluate(pred_rate, on=)` | $\lambda$ | $\hat\lambda$ | $e$ | 1 (Poisson) |
| severity | `Task.evaluate_severity(pred_severity, on=)` | `mu_true` | $\hat\mu$ | $e\lambda$ | 2 (gamma) |
| pure premium | `Task.evaluate_pure_premium(pred_premium, on=, power=1.5)` | `pp_true` | $\widehat{pp}$ | $e$ | $p \in (1, 2)$ |

$$
D_p(t, \hat t) = 2\, t^{2-p} f_p\big(\log(\hat t / t)\big),
\qquad
f_p(L) = \frac{(1 - p)\, e^{(2-p)L} - (2 - p)\, e^{(1-p)L} + 1}{(1 - p)(2 - p)}
= \sum_{k \ge 2} \frac{(2-p)^{k-1} - (1-p)^{k-1}}{k!} L^k
$$

($f_1(L) = e^L - 1 - L$, $f_2(L) = e^{-L} - 1 + L$; the series is used for
small $|L|$, so $D_p(t, t) = 0$ exactly and the relative error is about
$10^{-15}$ for every ratio). Then

$$
\text{Excess} = \frac{\sum_i w_i D_p(t_i, \hat t_i)}{\sum_i w_i},
\qquad
c^* = \frac{\sum_i w_i t_i}{\sum_i w_i},
\qquad
\text{Score} = 1 - \frac{\text{Excess}(\hat t)}{\text{Excess}(c^*)} .
$$

$c^*$ minimises Excess over constants for every $p$ (Bregman), clipped to
$[\min t, \max t]$. The frequency target keeps its v0.1 implementation and
results unchanged.

**Why these weights.** The unit deviance difference $d_p(y, \hat t) - d_p(y,
t)$ is affine in $y$. For severity, summing over the claims of policy $i$ and
taking expectations with $\mathbb E[\sum_j Y_{ij} \mid x_i] = e_i\lambda_i
\texttt{mu\_true}_i$ and $\mathbb E[N_i \mid x_i] = e_i\lambda_i$ gives
$\mathbb E[\sum_j d_2(Y_{ij}, \hat\mu_i) - d_2(Y_{ij}, \texttt{mu\_true}_i)
\mid x_i] = e_i\lambda_i D_2(\texttt{mu\_true}_i, \hat\mu_i)$, for every
family, tail ($\alpha > 1$) and $\rho$. For the pure premium, with $S_i$ the
total amount of policy $i$, $\mathbb E[e_i d_p(S_i/e_i, \widehat{pp}_i) - e_i
d_p(S_i/e_i, \texttt{pp\_true}_i) \mid x_i] = e_i D_p(\texttt{pp\_true}_i,
\widehat{pp}_i)$. Excess therefore is the expected excess observed deviance,
without noise from the claims (§8.1), and a severity model is scored on every
policy, weighted by its expected number of claims.

**`Report`** gains two fields at the end: `target` (`"frequency"`,
`"severity"` or `"pure_premium"`; default `"frequency"`) and `power` (1.0,
2.0 or $p$). For severity and pure premium the fields mean:

| Field | Severity | Pure premium |
| --- | --- | --- |
| `observed_deviance` | $\sum_{\text{claims}} d_2(Y_{ij}, \hat\mu_i) / \sum_i N_i$ (NaN without claims) | $\sum_i e_i\, d_p(S_i/e_i, \widehat{pp}_i) / \sum_i e_i$ |
| `oracle_observed_deviance` | the same with `mu_true` | the same with `pp_true` |
| `gini`, `oracle_gini`, `gini_ratio` | §8.3 with $x$ = cumulative $e\lambda$, $y$ = cumulative $e\lambda\,\texttt{mu\_true}$, sorted by $\hat\mu$ | §8.3 with $x$ = cumulative $e$, $y$ = cumulative $e\,\texttt{pp\_true}$, sorted by $\widehat{pp}$ |
| `calibration` | ratios $\sum w\hat\mu / \sum w\,\texttt{mu\_true}$, deciles of $\hat\mu$ by $w = e\lambda$ | ratios $\sum e\widehat{pp} / \sum e\,\texttt{pp\_true}$, deciles of $\widehat{pp}$ by $e$ |
| `n_policies`, `n_claims`, `total_exposure` | as in §8.3 | as in §8.3 |

with $d_p(0, \hat t) = 2\hat t^{2-p}/(2 - p)$ for $p < 2$. The calibration
field `exposure_share` holds the shares of $w$. `str(report)` names the
target for severity and pure premium; the frequency table keeps its v0.1
title (D-035, D-076). Validation of predictions is that of §8 (length, real
dtype, finite, $> 0$); `power` must be a real number in $(1, 2)$. The observed
deviances use the task's own claims of the policies of `on`; `on.claims` is
not looked at (like `on.X`).

### 10.8 Baselines (v0.2)

Decision: D-072.

- **`GammaGLM`**: $\log \mathbb E[\text{amount}] = \text{design}\cdot\theta$
  by IRLS (statsmodels, gamma family, log link) on the training claims; the
  design is that of `PoissonGLM` (39 columns of $X_\text{lin}$, then every
  other numeric column of `X`). It predicts $\hat\mu$ for every policy.
  Fitting on one row per policy with response $S_i/N_i$ and weight $N_i$
  gives the same estimates as one row per claim; the robust covariance is the
  sandwich with one score per policy (clustered by policy, since the claims
  of a policy share $\Theta$). Training data without claims, or with no more
  claiming policies than estimable columns, is refused with `ValueError`;
  degenerate columns follow §8.6. When IRLS raises, does not converge in 100
  iterations or gives non-finite estimates (Fisher scoring has no step
  control; it fails at extreme valid knobs such as `tail_alpha` near 1), the
  same estimate is computed by Newton's method with step halving on the
  gamma log-likelihood, which is strictly concave in the linear predictor;
  `converged` and `n_iter` then describe the Newton run (D-079).
- **`LightGBMTweedie`**: objective `tweedie`, `tweedie_variance_power` 1.5,
  weight $e_i$, the features and fixed hyperparameters of `LightGBMPoisson`.
  Amounts are measured in the unit $c = \bar\mu / \bar\lambda = \sum S
  \sum e / (\sum N)^2$ of the training data: the label is $S_i / (e_i c)$,
  `init_score` is $2 \log(\sum N / \sum e)$ (the logarithm of the overall
  pure premium in this unit, $(\sum N / \sum e)^2$), and predictions are multiplied by $c$. The model is then
  exactly invariant to the unit of money, and the expected starting hessian
  of a policy is its expected number of claims, the scale on which the
  shared hyperparameters were set (LightGBM's Poisson hessian carries a
  further factor $e^{0.7} \approx 2$, its `poisson_max_delta_step`, so the
  two scales agree up to that factor; D-080). It predicts $\widehat{pp}$ (per
  year).
- **`Null(target=...)`** and **`Oracle(task, target=...)`** take a keyword
  `target` (`"frequency"`, the default, `"severity"` or `"pure_premium"`):
  `Null` predicts $\sum N/\sum e$, $\sum S/\sum N$ or $\sum S/\sum e$ of the
  training data; `Oracle` returns `lambda_true`, `mu_true` or `pp_true`.
- **`coefficient_recovery(task, model=None, *, target="frequency")`**: with
  `target="severity"` it compares a `GammaGLM` (by default fitted on the
  training part of `task.split()`) with
  `task.card().severity_linear_coefficients` by the robust joint
  Wald test of §8.4. It needs a log-linear severity truth ($w_\text{lin} =
  1$) and amounts of finite variance (`tail_prob` 0 or `tail_alpha` > 2;
  otherwise the scores have infinite variance and the Wald statistic has no
  chi-squared limit), and refuses other tasks with `ValueError` (D-079).
- **`Model`**: a runtime-checkable protocol with `fit(data)` and
  `predict(data)`, for every target; `FrequencyModel` is a `Model`.

The product of a frequency and a severity model is a pure-premium model:
$\widehat{pp} = \hat\lambda\hat\mu$.

### 10.9 Command line

`insbench generate --out DIR [--level L] [--n-policies N] [--dgp-seed D]
[--seed S] [--set KEY=VALUE ...] [--format csv|parquet] [--overwrite]`
(defaults: level 0, 100 000 policies, seeds 0, CSV) calls `make_task` and
writes `DIR/policies.<ext>` (`Dataset.to_frame()` of all policies),
`DIR/claims.<ext>`, `DIR/truth.<ext>` (all policies) and `DIR/card.json`
(`Card.to_json()`). `--set` gives a knob override; its value is parsed as
JSON when possible (`weights=[0.3,0.3,0.4]`, `tail_prob=0.05`) and taken as a
string otherwise (`severity_family=lognormal`); one `--set` may take several
items. CSV is written by pandas without the index, with LF line endings and
floats as their shortest repr, which reads back exactly with a correctly
rounding reader (Python `float`, `pandas.read_csv` from pandas 3.1 on, or
with `float_precision="round_trip"` before; the default parser of pandas
before 3.1 can be about 1e-12 relative off). Parquet needs the optional extra `insbench[parquet]`
(pyarrow); without it the command fails with a message naming the extra.
Existing files are not overwritten without `--overwrite`; nothing is
written until every input is checked, and a failed run leaves DIR as it was.
After a run, a warning on stderr names tables of the other format left in
DIR, which the new `card.json` does not describe. `insbench levels` prints
every column of `list_levels()`, one block per level; `insbench --version`
prints the version. Exit status: 0 on success (one summary line on
stdout), 2 for errors in the arguments or knobs, 1 when the output cannot be
written (existing files, a missing drive, a write error, missing pyarrow,
`MemoryError`), 130 on Ctrl-C; errors are one line on stderr. `python -m
insbench` is the same program (D-070, D-081).

### 10.10 Acceptance protocol for v0.2

- **Mean severity.** On 1 000 000 policies (`dgp_seed` 1000, `seed` 1000),
  at levels 0, 1 and 2, in each of three settings: the defaults (gamma, no
  tail, $\rho = 0$); lognormal with `tail_prob` 0.05, `tail_alpha` 2.5,
  $\rho = 0.5$; gamma with `tail_prob` 0.05, `tail_alpha` 2.2, $\rho = -0.5$:
  $\sum \texttt{amount} / \sum N$ is within ±5 % of `target_sev`. About 56 000
  claims; the coefficient of variation of one amount is at most about 2.3
  (body and tail at most 2.07, §10.4, with the spread of `mu_true` and of
  $g$), so the relative sd of the mean is at most about 1 % and ±5 % is a
  band of about 5 sd (D-047 style argument in D-071).
- **Severity coefficients.** Level 0, in each of the 20 acceptance worlds
  (`dgp_seed` 1000–1019, `seed` = `dgp_seed`, 200 000 policies, training part
  of `split("random", 0.2)`): `coefficient_recovery(task,
  target="severity")` gives a robust joint Wald p ≥ 0.001.
- **Frequency unchanged.** The golden snapshots of v0.1 (`world_l*_d*.json`:
  features, exposure, claim counts, λ and the split) are byte-identical, and
  for each of the six new knobs a non-default value leaves the policies
  table, λ and the split unchanged.

Scores of the baselines for severity and pure premium are reported results
(`benchmarks/score_table.py --targets`), not criteria.

The criteria are implemented in `tests/test_acceptance.py` with those of §9
(marked slow); besides `PoissonGLM` it fits `GammaGLM` at level 0 and scores
`Null` and `Oracle` for all three targets at every level; about 75 s and
1.2 GB peak memory. Result: every criterion holds except "Severity
coefficients", which holds in 19 of 20 worlds; `dgp_seed` 1015 has p =
1.06e-4 (open owner decision, §11, D-071).

## 11. Open items

- Calibration targets and sources for §4, the anchors of §5.3 and the level
  presets (owner; see calibration.md). Two modelling choices have no source
  yet: the young-driver/power prior of the interaction signs (§5.4; it holds
  for the pair, not for the triple with density) and the
  exaggerated driver-age U of level 1 (§7).
- λ is not bounded off $R$ (§5.5): whether plausible extrapolation at corners
  of the feature box should be guaranteed, which would need a new rule and a
  test over the box. At level 2 λ reaches 65.1 at a corner against 1.32 on
  $R$.
- Ceilings separate linear, additive and interaction structure. At
  `interaction_order` 3 the truth is a sum of functions of triples, and no
  computed ceiling separates pairwise from three-way structure.
- Nearly constant truth: when λ varies only in its last bits, Excess($c^*$)
  is of order $10^{-33}$ and Score is a meaningless large negative number.
  Whether Score should be undefined below a relative threshold of
  Excess($c^*$).
- Whether the tolerance $10^{-9} W$ in the decile rule (§8.3) is acceptable in
  the definition.
- λ = 0 and zero exposure are rejected by `evaluate`; a later world that can
  produce them needs a rule for deciles without expected claims.
- Score is unbounded below and `gini_ratio` can be negative; whether
  leaderboards that average Scores need a floor (a presentation decision).
- `MAX_CONDITION` ($10^4$) is a degeneracy guard; lowering it to about
  $10^3$ would make it enforce the $10^{-10}$ reproducibility budget itself.
- Whether a positive subnormal `frailty_var` should be rejected by validation
  instead of being raised to the smallest normal float (§5.5).
- `n_noise_features` = 200 at 1 000 000 policies needs about 1.9 GB for
  sampling alone, so that `make_task` as a whole exceeds its 2 GB budget: lower the limit, store
  noise as float32 (changes data), or state that the budget applies to the
  level presets only.
- `PoissonGAM` on a few thousand policies warns that the estimate may not
  exist in about a third of worlds; whether it should use fewer knots when
  there are few claims, and whether such a fit should report a NaN covariance
  so that coefficient recovery refuses it.
- Whether to add Python 3.15 to CI.
- v0.2: the acceptance criterion "Severity coefficients" (§10.10) is
  anti-conservative at 200 000 policies (about 9 000 training claims):
  measured size 0.33 % per world at the 0.001 level on tuning worlds, about
  6.5 % that at least one of 20 correct worlds fails. It fails in
  acceptance world 1015 (p = 1.06e-4). Owner decision: keep it, or run it on
  1 000 000 policies, where the measured size is nominal (D-071).
- v0.2: the default `target_sev` (2 000) and the severity anchors have no
  source (calibration.md lists candidate sources). The body shapes are fixed
  at coefficient of variation 1 (gamma κ = 1, lognormal σ = √log 2, D-066);
  whether κ and σ become knobs.
- v0.2: frequency and severity relativities are strongly aligned, since the
  two truths share five of six directions and the shape anchors (D-065):
  corr(log λ, log `mu_true`) over policies has medians 0.71, 0.73 and 0.54
  at levels 0, 1 and 2 (calibration.md). Whether this is realistic has no
  source; a freMTPL2 aggregate of frequency against severity relativities by
  feature is the candidate check.
- v0.2: class ceilings exist for the frequency only. Linear and additive
  ceilings of the severity and the pure premium (a projection under the gamma
  or Tweedie deviance with weights eλ or e) are not computed.
- v0.2: with `tail_alpha` ≤ 2 the continuous amount distribution has
  infinite variance. The mean severity of a portfolio then converges slowly
  (one claim carried up to 48 % of the total amount of 200 000 policies at
  α = 1.5), severity Scores can be large negative numbers, and severity
  recovery is refused. Whether users need a warning, or whether α should be
  bounded above 2.
- v0.2: `LightGBMTweedie` with the fixed hyperparameters of
  `LightGBMPoisson` fits noise below about 100 000 policies (median Score
  −5.25, −3.12 and −10.05 at 10 000 policies at levels 0, 1 and 2 on
  `dgp_seed` 0–4). Whether the
  Tweedie model gets fixed hyperparameters of its own (a D-044-level
  decision).
