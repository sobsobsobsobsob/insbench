# insbench specification: data generating process and evaluation

Status: **the specification of v0.1, in agreement with the code of that
version.** Requirements come from [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md);
deviations and their reasons are in [decisions.md](decisions.md) (cited as
D-0xx). Numbers marked *(prov.)* are provisional: the feature-distribution
parameters have no calibration source yet (see
[calibration.md](calibration.md)). The level presets of §7 were tuned on
`dgp_seed` 0–99 (D-028). Two parts of this text still need the owner's
approval: the saturation of the `nonlin` and `inter` summands (D-027) and
the level-1 value of `signal_strength` (D-028).

Severity (v0.2), high-cardinality features and time (v0.3) and data defects
(v0.4) are out of scope here, except for §10.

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
| $q$ | `step_share` |
| $d$ | `dependence_strength` |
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
  `claims`, `split`, and `corruption`, reserved for v0.4 (sample).
- Every quantity that may grow later gets its own sub-stream, so growth never
  shifts existing draws: one stream per feature, per noise column, per
  interaction term.
- Every sample stream is used for exactly one vectorised draw of length $n$,
  so a task with fewer policies is a prefix of a task with more (features,
  exposure, truth and counts; not the split).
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
| `ref/<feature>` | world | as `features/<feature>`, $n_R$ policies | features of $R$ |
| `ref/exposure/full`, `ref/exposure/partial` | world | as `exposure/...` | exposure of $R$ |
| `lin/<numeric feature>` | world | 1 uniform | magnitude of $b_j$ |
| `lin/<categorical feature>` | world | 1 standard normal per level | level effects $\gamma$ |
| `nonlin/<feature>` (4 smooth features) | world | 6 uniforms, 10 standard normals, 1 uniform | knots, coefficient noise, weight $\omega_j$ |
| `nonlin/steps_<feature>` (3 step features, only if $q > 0$) | world | 2 uniforms, 3 standard normals, 1 uniform | quantile levels, segment levels, weight $\omega'_j$ |
| `inter/pairs` or `inter/triples` | world | 1 uniform per whitelist entry | permutation of the whitelist |
| `inter/term_<kk>` | world | 1 uniform, then 1 standard normal per level of each categorical factor, in factor order | weight $\omega''_k$, level scores |
| `features/<feature>` | sample | one draw per policy (Beta, exponential, Poisson, Gamma, binomial, uniform or normal, §4) | the nine sampled features |
| `features/aux_<jj>` | sample | 1 standard normal per policy | noise feature `aux_jj` |
| `exposure/full`, `exposure/partial` | sample | 1 uniform; 1 Beta(0.9, 1.3) per policy | exposure (§4.5) |
| `frailty` | sample | 1 Gamma per policy, only if $\varphi > 0$ | $\Theta$ |
| `claims` | sample | 1 Poisson per policy | $N$ |
| `split/random` | sample | 1 uniform per policy | train/test split (§3.1) |

The nine sampled features are `driver_age`, `licence_years`, `bonus_malus`,
`vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `region` and
`density`; `area` is derived from `density` and has no stream. `<kk>` counts
the selected terms from `01` in order of selection; it is not the whitelist
position. Components with zero weight create none of their streams (D-024).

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

The DAG and its parameters are the same in every world (D-020). $d$ (default
1) multiplies every coupling term below; $d = 0$ removes the coupling, $d > 1$
strengthens it. Logical constraints (licence ≤ age − 18, area derived from
density) are not affected by $d$.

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
| `density` $D$ | float64 | $\log D = \bar m + d\,(m_r - \bar m) + 1.1 Z$, $Z \sim N(0, 1)$, then $D$ clipped to $[1, 30\,000]$; $m_r$ in §4.3 |
| `area` | ordered categorical `A`–`F` | from $D$: A < 50 ≤ B < 200 ≤ C < 500 ≤ D < 2000 ≤ E < 10 000 ≤ F |
| `aux_01`… | float64 | noise features, §4.4 |
| exposure $e$ | float64 | §4.5 |

Columns of `X` in this order; noise features last. Categorical columns use
fixed category lists; the first category is the reference level in one-hot
designs. `vehicle_brand`, `fuel` and `region` are drawn by inverse CDF: one
uniform per policy compared with the (row-wise) cumulative probabilities.

Exact population values at $d = 1$ (computed from the distributions above,
recomputed by `tests/test_portfolio.py`): driver age mean 45.58, sd 14.27;
licence years mean 25.11, corr(age, licence) 0.980; bonus-malus mean 57.40,
sd 14.16, at 50 for 63.85 %, 90th percentile 76; vehicle age mean 6.68, sd
5.593; power mean 6.47, sd 1.463; fuel petrol / diesel / hybrid 45.45 / 49.88
/ 4.67 %; density median 261.7 (5–95 %: 16.2–4 603), log density mean 5.586,
sd 1.745; area shares A–F 18.49 / 26.18 / 17.98 / 23.73 / 12.23 / 1.39 %;
exposure mean 0.5570 years with 25 % full years.

### 4.1 Bonus-malus (integer arithmetic)

A table $T[l, k]$ for $l \in 0..13$, $k \in 0..8$: start at 100; apply
$b \leftarrow \max(50, \lfloor 95 b / 100 \rfloor)$ $l$ times (claim-free
years), then $b \leftarrow \min(230, \lfloor 125 b / 100 \rfloor)$ $k$ times
(recent penalised claims).

`bonus_malus` $= T[\min(13, \lfloor d L \rfloor), K]$ with
$K = \min(8, \text{Poisson}(0.20 + 0.15\, d\, \mathbb 1[L < 3]))$.

### 4.2 Vehicle brand

$\Pr(b \mid P) \propto \pi_b \exp\{d\, \alpha_b (P - 6.4)/2\}$ with

| | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B09 | B10 | B11 | B12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\pi_b \propto$ | 12 | 10 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 3 | 2 | 1 |
| $\alpha_b$ | −0.6 | −0.4 | −0.3 | −0.2 | −0.1 | 0 | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 |

### 4.3 Region medians of density

$m_r = \log(\text{median}_r)$ with medians (people/km², R01…R20):
1200, 45, 300, 90, 2500, 150, 60, 700, 35, 220, 400, 80, 1600, 120, 55, 500,
260, 70, 900, 180. $\bar m = \sum_r \Pr(r)\, m_r$.

### 4.4 Noise features

`n_noise_features` $= k$ columns `aux_01`…`aux_k` (neutral names, so they do
not reveal themselves): $\text{aux}_j = \rho_j u_j + \sqrt{1 - \rho_j^2}\,
\varepsilon_j$, $\varepsilon_j \sim N(0, 1)$ from `features/aux_<jj>`, with
$\rho_j = 0.5\,\min(d, 1.9)$ for odd $j$ and 0 for even $j$. $u_j = (g(x) -
\mu)/\tau$ is a fixed standardisation of base feature number $(j - 1) \bmod 5$
of this table:

| # | Base feature | $g(x)$ | $\mu$ | $\tau$ |
| --- | --- | --- | --- | --- |
| 0 | `driver_age` | $x$ | 45.58 | 14.27 |
| 1 | `bonus_malus` | $x$ (not logged) | 57.40 | 14.16 |
| 2 | `vehicle_age` | $x$ | 6.680 | 5.593 |
| 3 | `density` | $\log x$ | 5.586 | 1.745 |
| 4 | `vehicle_power` | $x$ | 6.473 | 1.463 |

$\mu$ and $\tau$ are the population mean and sd at $d = 1$, rounded to four
significant digits; they never depend on the sample. At level 2 the correlated
columns are `aux_01` (driver_age), `aux_03` (vehicle_age), `aux_05`
(vehicle_power), `aux_07` (bonus_malus) and `aux_09` (density). Noise features
never enter λ.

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

**Least squares.** Every residualisation solves one least-squares problem on
$R$: the columns are centred on $R$ and scaled to unit root mean square, and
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
is passed through $\operatorname{sat}$ and standardised again before it is
weighted; interaction factors are saturated too (§5.4). Saturation acts on one
function of one feature (in `nonlin`) or one term (in `inter`) at a time,
before any residualisation, so `nonlin` stays additive and `inter` stays a
pure interaction. Every mean and sd is measured on the values that the
evaluation code itself produces on $R$.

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
central part) apart. Coefficients (10 per feature):
$\beta_j = \beta_j^\text{anchor} + 0.5\, \operatorname{sd}(\beta_j^\text{anchor})\, \xi$,
$\xi \sim N(0, I_{10})$, where $\beta_j^\text{anchor}$ is the least-squares
fit of the anchor on 1001 equally spaced points of $[l_j, h_j]$ (design: an
intercept and all B-splines but the last, which sum to one) and
$\operatorname{sd}$ is the population sd of its 10 entries. Anchor shapes:

| Feature | Anchor $a(t)$ | Shape |
| --- | --- | --- |
| `driver_age` | $e^{-(A-18)/7} + 0.3 \max(0, (A-70)/20)^2$ | high for young drivers, slight rise after 70 |
| `vehicle_age` | $-(1 - e^{-V/4})$ | decreasing, saturating |
| `bonus_malus` | $\log(\text{BM}/50)^2 = (t + \log 2)^2$ | convex increasing |
| `density` | $-e^{-\log D / 3}$ | concave increasing |

Shape weights $\omega_j \sim \text{Uniform}(0.5, 1.5)$. The summand is
$\tilde f_j = \operatorname{std}\operatorname{sat}(\operatorname{std} f_j)$.
The DGP knots are random per world and do not coincide with `PoissonGAM`'s
knots (D-022).

**Step part** (only if $q > 0$). For `driver_age`, `vehicle_age`,
`bonus_malus`, on the raw scale $x$: let $v_1 < \dots < v_m$ be the distinct
values on $R$, $C(v)$ the number of policies of $R$ with $x \le v$, and
$Q(p)$ the smallest $v_i$ with $C(v_i) \ge p\, n_R$. Two uniforms from
`nonlin/steps_<feature>` give sorted levels $q_1 \le q_2$ in $[0.2, 0.8]$.
Then

- $a = \min(Q(q_1), v_{m-2})$ and $b = Q(q_2)$;
- atom correction: if $b \le a$, $b$ is the $q_2$-quantile of the policies
  above $a$, the smallest $v_i$ with $C(v_i) \ge C(a) + q_2 (n_R - C(a))$;
- $b$ is clamped to $[\text{next value above } a,\ v_{m-1}]$, so each of the
  segments $x \le a$, $a < x \le b$, $x > b$ holds at least one distinct value
  of $R$;
- fewer than 3 distinct values raise `WorldError`.

$s_j(x) = \ell_1, \ell_2, \ell_3$ on the three segments, $\ell \sim N(0,
I_3)$; weights $\omega'_j \sim \text{Uniform}(0.5, 1.5)$; the summand is
$\tilde s_j = \operatorname{std}\operatorname{sat}(\operatorname{std} s_j)$.
The levels $q_1, q_2$ lie in $[0.2, 0.8]$, but the realised shares of $R$ at
or below the thresholds do not, because the integer features have atoms
(63.85 % of policies have bonus-malus 50). Over `dgp_seed` 1–40 ($d = 1$), the
share at or below $b$ reached 0.96 (above 0.85 for bonus_malus in 10 of the 40
worlds and for vehicle_age in 2), and the share at or below $a$ reached 0.84.

**Orthogonalisation** (D-016), in two steps:

$$
g_\text{smooth} = \operatorname{std}\,\operatorname{res}\Big(\sum_j \omega_j \tilde f_j \,\Big|\, X_\text{lin}\Big),
\qquad
g_\text{step} = \operatorname{std}\,\operatorname{res}\Big(\sum_j \omega'_j \tilde s_j \,\Big|\, [X_\text{lin}, g_\text{smooth}]\Big)
$$

$$
z_\text{nonlin} = \operatorname{std}\big(\sqrt{1-q}\, g_\text{smooth} + \sqrt{q}\, g_\text{step}\big)
$$

$g_\text{smooth}$ is orthogonal to $X_\text{lin}$, so $g_\text{step}$ is
computed as the residual on $X_\text{lin}$ followed by one projection on
$g_\text{smooth}$. The residualisation coefficients (39 per step) are part of
the world and stored in the card: $z_\text{nonlin}(x)$ is a function of $x$
for any policy, not only for $R$. For $q = 0$, $z_\text{nonlin} =
g_\text{smooth}$.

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
\tilde p_k = \operatorname{std}\operatorname{sat}(\operatorname{std} p_k).
$$

**Additive basis $S$.** For every numeric feature of the selected terms,
built from its distinct values $v_1 < \dots < v_m$ on $R$, on the scale of
$t_j$, on the base interval $[t_j(v_1), t_j(v_m)]$ (arguments clamped to it):

- $m \le 12$ (`vehicle_power`; `bonus_malus` at small $d$): piecewise-linear
  B-splines with a knot at every value. On $R$ they are the indicators of the
  values, so they represent every function of the feature;
- $m > 12$: cubic B-splines with 5 interior knots (9 functions, 8 degrees of
  freedom next to the intercept). With $M$ the number of policies of $R$
  whose value lies strictly between $v_1$ and $v_m$, knot $r = 1..5$ is the
  smallest value among $v_2, \dots, v_{m-1}$ at which their cumulative count
  reaches $\lceil r M / 6 \rceil$, moved up to the next unused value where
  atoms make two knots coincide (and down where needed to leave room for the
  remaining knots).

Categorical features add no columns: their one-hot columns are in
$X_\text{lin}$. The design $[X_\text{lin}, S]$ drops the $t_j$ column of each
feature that has a basis and, for each feature, the basis function with the
largest column sum. Knots at distinct data values make it full rank
(Schoenberg–Whitney conditions).

**Projection.**

$$
z_\text{inter} = \operatorname{std}\,\operatorname{res}\Big(\sum_k \omega''_k\, \tilde p_k \,\Big|\, [X_\text{lin},\ z_\text{nonlin},\ S]\Big)
$$

$z_\text{nonlin}$ enters only if $w_\text{nonlin} > 0$ (D-024). It is not
put into the factorisation, because it is close to the span of $S$ when all
its features have a basis: the products and $z_\text{nonlin}$ are both
residualised on $[X_\text{lin}, S]$, and the residual of the products is then
projected on the residual of $z_\text{nonlin}$; this equals the joint
projection. The residual is a pure interaction: no additive model in those
features can represent it. The stored fit is 39 design coefficients plus one
spline per feature, shifted to mean 0 on $R$.

### 5.5 Linear predictor, intercept, counts

$$
\eta = \sum_{k:\, w_k > 0} \sqrt{w_k}\, z_k,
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

so that the exposure-weighted mean of λ on $R$ equals `target_freq` (D-021),
up to a relative error of about $10^{-15}$. The logarithm of the sum is
computed with a shift by $\max_R s\tilde\eta$ to avoid overflow.

**Guards.** $\lambda = \max\big(\exp(\beta_0 + \operatorname{clip}(s
\tilde\eta, -300, 300)),\ \lambda_\text{min}\big)$ with $\lambda_\text{min}$
the smallest positive normal float64 (about $2.2 \times 10^{-308}$), so λ is
finite and positive for every valid policy and knob setting. The clip has not
been active on any reference sample (`reference["n_clipped"]` counts it); the
floor is reachable only for `target_freq` below about $10^{-170}$.

**Off the reference sample.** Saturation bounds the summands, not the linear
fit that the residualisation subtracts, so λ is not bounded off $R$. Over the
level 1 and 2 presets with `dgp_seed` 1–10, $|z_\text{nonlin}|$ reaches 17.1
at corners of the box of valid feature values against at most 9.6 on $R$; in
the level-1 world with `dgp_seed` 1, a valid policy at such a corner has
$\lambda = 57.5$ a year, 575 times `target_freq`, against a maximum of 1.98 on
$R$.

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
$R$ depends on `dgp_seed` and the knobs `dependence_strength` and
`full_year_share`, not on `seed` or `n_policies`. $n_R$ is part of the
definition of a world; a smaller $R$ (internal argument `n_ref` $\ge 1000$,
for tests only) is a prefix of a larger one. Components with zero weight are
not evaluated and their streams are not used (D-024). The world stores
summary statistics of $R$ (`world["reference"]`: exposure, mean and quantiles
of λ, sd of log λ, expected share of policies with a claim, variance shares,
`n_clipped`).

Building a world at a level preset takes under a second on one laptop core.

### 5.7 Knob validation (v0.1)

| Knob | Valid values |
| --- | --- |
| `target_freq` | $(0, 2]$ |
| `signal_strength` | $(0, 3]$ |
| `weights` | three numbers ≥ 0 whose sum is within $10^{-9}$ of 1; not rescaled |
| `n_interactions` | integer, 0 … 8 (order 2) or 0 … 4 (order 3); ≥ 1 if $w_\text{inter} > 0$ |
| `interaction_order` | 2 or 3 |
| `step_share` | $[0, 1]$ |
| `frailty_var` | $[0, 10]$ |
| `n_noise_features` | integer, 0 … 200 |
| `dependence_strength` | $[0, 2]$ |
| `full_year_share` | $[0, 1]$ |
| `n_policies` | integer ≥ 1 |

Real-valued knobs accept Python and numpy integers and floats. Integer knobs
and `n_policies` also accept floats with an integral value (`1e6`). `bool`,
strings, NaN and infinities are rejected. A value of the wrong kind raises
`TypeError`; a value of the right kind outside its range raises `ValueError`.
Unknown keys raise `ValueError` naming the closest valid key; a knob from a
future version raises `NotImplementedError` whenever it is present (D-024).

## 6. Output tables (v0.1)

- `policies` = `Dataset.to_frame()`: `policy_id` (int64, 1…n), the features
  of §4 in the order of `portfolio.FEATURES`, `aux_01`…`aux_k`, `exposure`
  (float64), `claim_count` (int64), with a fresh `RangeIndex`.
- `truth` = `Task.truth(on)`: `policy_id` (int64) and `lambda_true` (float64),
  one row per policy of `on`, in its order. Never part of `X`.

`Task.data` returns a new, independent `Dataset` on every access; nothing
done to it, to split parts or to the tables above changes the task.

### 6.1 Card

`Task.card()` returns a `Card` with the fields `insbench_version`,
`numpy_version`, `level`, `n_policies`, `dgp_seed`, `seed`, `knobs` (all
resolved knobs), `feature_dag`, `world` (`World.to_dict()`: `dgp_seed`,
`n_ref`, `knobs`, `sd_eta`, `beta_0`, `log_clip`, the parameters of each
component, `linear_coefficients` (§8.4) and `reference` (§5.6)),
`calibration`, `data_license` and `disclaimer`.

`calibration["targets"]`: `frequency` (`target_freq`), `sd_log_lambda`
($s$), `full_year_share`. They hold exactly on $R$. `calibration["achieved"]`,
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

Presets tuned on `dgp_seed` 0–99 with the protocol of §9 (D-023, D-028).

| Level | Name | $w$ (lin / nonlin / inter) | $s$ | $\varphi$ | `n_noise_features` | `n_interactions` | `step_share` | Expected winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `glm` | 1 / 0 / 0 | 0.6 | 0.1 | 0 | 0 | 0 | `PoissonGLM` (≈ oracle) |
| 1 | `smooth` | 0.4 / 0.6 / 0 | 0.45 | 0.3 | 0 | 0 | 0 | `PoissonGAM` |
| 2 | `interactions` | 0.3 / 0.3 / 0.4 | 0.6 | 0.3 | 10 | 3 | 0.3 | `LightGBMPoisson` |

All levels: `target_freq` 0.10, `interaction_order` 2, `dependence_strength`
1.0, `full_year_share` 0.25. Levels 3 (`geography`, v0.3) and 4 (`real_life`,
v0.4) are listed by `list_levels()` and raise `NotImplementedError`.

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
inside.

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

Fields, in order (deviances per unit of exposure):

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
world. For $w_\text{lin} < 1$ the slopes and level effects are the "effective
linear coefficients" (zero for $w_\text{lin} = 0$) and α is only the constant
of that decomposition, not a quantity a GLM estimates.

`coefficient_recovery(task, model=None)` refuses a task with $w_\text{lin} <
1$ (`ValueError`); by default it fits `PoissonGLM` on the training part of
`task.split()`. It reports per coefficient the estimate, the robust standard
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

All baselines predict annual frequencies; the regressions fit
$N \sim \text{Poisson}(e \exp(\text{design} \cdot \theta))$ by IRLS
(statsmodels, log link, offset $\log e$).

- **`Null`**: the constant $\sum N / \sum e$ of the training data.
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
  (Schoenberg–Whitney). At level 1 the design has 83 columns.
- **`LightGBMPoisson`**: objective `poisson`, `init_score` $= \log e +
  \log(\sum N / \sum e)$ on the training data; `vehicle_brand`, `fuel`,
  `region` as LightGBM categorical features, `area` by its rank, numeric
  columns as they are. Fixed hyperparameters (D-022): `num_boost_round` 400,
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

## 9. Acceptance protocol for v0.1

- **Data:** `n_policies` 200 000, `seed` 0, `split("random", test_size=0.2)`;
  Scores on the test part.
- **Worlds:** presets are tuned on `dgp_seed` 0–99; the criteria are checked on
  `dgp_seed` 1000–1019, which are not used while tuning (D-023).
- **Level 0:** `PoissonGLM` Score ≥ 0.95 in each acceptance world; coefficient
  recovery: Wald p ≥ 0.001 in each of the 20 worlds.
- **Levels 1 and 2:** the expected winner has the strictly highest Score among
  `PoissonGLM`, `PoissonGAM` and `LightGBMPoisson` (`Null` and `Oracle`
  excluded) in at least 18 of 20 worlds, and its median Score exceeds the
  second-best median by ≥ 0.05.
- **Frequency:** on 1 000 000 policies (`dgp_seed` 1000, `seed` 0, levels 0–2)
  ΣN / Σe is within ±2 % of `target_freq`.

The protocol is implemented by `tests/test_acceptance.py` (marked slow; run
with `pytest --runslow`). `benchmarks/generation.py` checks the performance
criterion of the overview (1 000 000 policies), and
`benchmarks/score_table.py` produces the table of Scores by level and world
with the same data protocol.

**Feasibility estimates.** For log-normal λ with log-sd $s$, Excess($c^*$) per
unit exposure ≈ $\mathbb E[\lambda]\, s^2$: $0.1 \cdot 0.36 = 0.036$ at levels
0 and 2 and $0.1 \cdot 0.2025 = 0.020$ at level 1. The generated λ has a
heavier right tail; on the test part at `dgp_seed` 0 the values are 0.044
(level 0) and 0.023 (level 1). With 40 000 test policies (Σe ≈ 22 000) the
summed Excess($c^*$) is about 1 000 at level 0 and 500 at level 1. A correctly
specified model with $p$ parameters fitted on 160 000 policies has an expected
summed test Excess of about $p \cdot n_\text{test}/n_\text{train} = p/4$: about
10 for the GLM at level 0 ($p = 39$, Score ≈ 0.99) and about 21 for the GAM at
level 1 ($p = 83$), which caps the GAM's Score near 0.96 before its
approximation error. The relative sd of ΣN/Σe on 1 M policies is about 0.5 %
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

- Owner approval of the saturation of `nonlin` and `inter` (D-027) and of
  `signal_strength` 0.45 at level 1 (D-028).
- Calibration targets and sources for §4 and the level presets (owner; see
  calibration.md).
- λ is not bounded off $R$ (§5.5): whether plausible extrapolation at corners
  of the feature box should be guaranteed, which would need a new rule and a
  test over the box.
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
  sampling alone, over the 2 GB budget of `make_task`: lower the limit, store
  noise as float32 (changes data), or state that the budget applies to the
  level presets only.
- `PoissonGAM` on a few thousand policies warns that the estimate may not
  exist in about a third of worlds; whether it should use fewer knots when
  there are few claims, and whether such a fit should report a NaN covariance
  so that coefficient recovery refuses it.
- Whether to add Python 3.15 to CI.
