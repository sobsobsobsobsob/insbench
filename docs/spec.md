# insbench specification: data generating process and evaluation

Status: **the specification of v0.1, v0.2, v0.3, v0.4 and v1.0**. §1–§10
agree with the code of v0.1 and v0.2 (v0.2, severity and pure premium: §10,
which extends and overrides the earlier sections where they disagree). v0.3,
complex features and time, is §12, which extends and overrides the earlier
sections where they disagree; it was written ahead of its implementation.
v0.4, real life (data defects, the clean truth kept separately, level 4), is
§13, which extends and overrides §1–§12 where they disagree; it was written
ahead of its implementation, and the earlier sections carry one-line
pointers to it where it makes an exception. v1.0, the frozen benchmark (the
data freeze, the knob `world_structure`, the task suite with hidden worlds,
the leaderboard, the public interface and semantic versioning), is §14,
which extends and overrides §1–§13 where they disagree; it was written ahead
of its implementation, its table "Where §14 overrides earlier sections"
lists the places, and §14.12 gives the status of every item of §11.
Requirements come from [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md);
deviations and their reasons are in [decisions.md](decisions.md) (cited as
D-0xx). Numbers marked *(prov.)* are provisional: the feature-distribution
parameters have no calibration source yet (see
[calibration.md](calibration.md)); from v1.0 such a number in §1–§13 has the
status "frozen, no source", and in §14 it is a number fixed later by the run
named with it (§14.12.6). The level presets of §7 were tuned on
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
the owner on 2026-12-12). The owner decisions that were open for this text
(the calibration of §4, of the level presets and of the provisional priors,
the acceptance criterion "Severity coefficients" of §10.10, which failed in
acceptance world 1015 at 200 000 policies, and the severity priors) were
taken on 2026-12-17 (D-177, D-179; §14.12).

Owner decisions of 2026-12-15 for v0.3 (§12): two nominal weight knobs for
the vehicle-model and postcode effects, and the high-cardinality columns that
the truth uses in the reference sample (D-084, amending D-056); the level-3
acceptance criteria (D-085); start and claim dates always generated and kept
outside `X`, with `lambda_true` and `mu_true` as averages over the policy's
period under concept drift or inflation, which amends hard invariant 4
(D-086); renewals and cancellations deferred (D-087); a public
`postcode_table` (D-088); the flat `PoissonGLM`, a new `PoissonGLMM` and an
unchanged `GammaGLM` (D-089); fresh acceptance worlds `dgp_seed` 2000–2019
for the v0.3 criteria (D-090); provisional v0.3 constants (D-091). The
level-3 preset and the drift settings are tuned on `dgp_seed` 0–99 (D-098;
D-107, whose candidate list of $\kappa$ D-125 continued) and stay provisional
in the sense of D-091.

Owner decisions of 2026-12-16 for v0.4 (§13): `Task.data` and the split parts
are the observed data, the split is decided on policies with test parts of
original records only, evaluation, `truth` and `ceilings` use the clean
values by policy, a new `Task.clean_data`, `Card.corruption` and card schema
4 (D-126); the baselines handle defects internally (D-127); renewals and
cancellations are deferred again (D-128); the v0.4 acceptance criteria and
fresh worlds `dgp_seed` 3000–3019 (D-129); duplicates are zero-claim copies
with offset ids (D-130); a knob `exposure_error_rate` and recorded exposure
above 1 (D-131); freMTPL2 aggregates as calibration sources, every other new
constant provisional (D-132). The level-4 preset is tuned on `dgp_seed` 0–99
(D-139, D-140) and stays provisional.

Owner decisions of 2026-12-17 for v1.0 (§14, where they are cited as O1–O8): an
off-by-default knob `world_structure` plus declared tracks and the mark
`family-informative`, with the no-go rule of D-174 (D-171 to D-174 as to
the route); the public interface at 1.0 with its breaking items and the
declaration of internal modules (D-175); CI during the stage, the
repository private until `1.0.0rc1` (D-185); the master key and the
leaderboard in this repository (D-186); keyed sample streams for hidden
suite tasks and the start date in the published test part, two amendments
of owner text (D-160, D-161); the data freeze as is, every constant without
a source "frozen, no source" (D-177); the leaderboard rules `2027.1-r1`,
submissions under CC0-1.0 and unattended scoring (D-167); D-071 decided:
the severity criterion of §10.10 on 1 000 000 policies plus the fresh
worlds 5000–5019 (D-179). The provisional constants of v0.1–v0.4 are frozen
by D-177.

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

v0.3 adds symbols of its own (notation table at the start of §12). Under
concept drift or inflation $\lambda_i$ is the expected annual frequency
given $x_i$ and the policy's period (§12.8, D-086). v0.4 adds the symbols of
the notation table at the start of §13; there $e_i \in (0, 1]$ is the clean
exposure, and the recorded exposure $\tilde e_i$ of the observed data lies in
$(0, 448/365]$ (§13.5, D-131).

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
  (sample), §10.2. v0.3 appends seven world roots and two sample roots,
  §12.2. v0.4 appends no root: its streams are sub-streams of `corruption`,
  §13.2.
- Every quantity that may grow later gets its own sub-stream, so growth never
  shifts existing draws: one stream per feature, per noise column, per
  interaction term.
- Every sample generator is used for exactly one vectorised draw, of length
  $n$ (of length $M = \sum_i N_i$ for `amounts`, §10.2, and for `claim_times`,
  §12.2), so a task with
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
`pp_true` (§10.7); the claims step also draws the amounts (§10.4). v0.3
(§12.3) adds the start dates, the high-cardinality columns and the claim
dates; under concept drift or inflation the truth also depends on the
policy's period (§12.8). v0.4 (§13.3) adds an observation layer after the
claims: with a defect knob positive, models see observed records derived
from the clean ones, while the truth and the evaluation stay clean.

### 3.1 Random split

`Task.split("random", test_size)` with `test_size` in $(0, 1)$: the test part
has $n_\text{test} = \lfloor \texttt{test\_size} \cdot n + 1/2 \rfloor$
policies, and both parts must be non-empty (`ValueError` otherwise). One
uniform per policy is drawn from `split/random`; the test part is the
$n_\text{test}$ policies with the smallest draws (ties to the smaller
`policy_id`). Both parts are sorted by `policy_id`. The split depends only on
`seed`, $n$ and `test_size`, not on `dgp_seed` or the knobs, and the test
part for a larger `test_size` contains the test part for a smaller one.
`"out_of_time"` arrives in v0.3: §12.9. With duplicate records (v0.4) the
split is still decided on policies, and only the training part holds copies:
§13.8.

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
  corr(age, licence) = 0.98 at every $d$, outside the knob's scope. They hold
  in the clean data; the input errors of v0.4 can break them in the observed
  data (§13.4).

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
v0.3 inserts `vehicle_model` and `postcode` before the noise features
(§12.3), and adds a sixth coupling (postcode, §12.5) and covariate drift
(§12.8).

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
It stays so in v0.3 (D-087), where its day count also fixes the policy's
period (§12.8). Changing `full_year_share` never reshuffles the partial
terms. It stays independent of the features in v0.4 (D-128). This is the
clean exposure, in $(0, 1]$; the recorded exposure of the observed data
(v0.4) may exceed 1: §13.5.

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

v0.3 adds the components `vehicle_model` and `postcode`, with weights of
their own (§12.6). On $R$ every component has mean 0 and sd 1, but the
components are correlated:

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
(`reference_sample(dgp_seed, *, n_ref)`; v0.3 adds the high-cardinality
columns that the truth uses, and with them a dependence on the counts that
define them, §12.3, D-084). A task with another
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
  the presets are in §7. In v0.3 `shares` has five keys (§12.6).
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
The six severity knobs of v0.2 and their ranges are in §10.1, the
eight knobs of v0.3 in §12.1, the five knobs of v0.4 in §13.1.

## 6. Output tables (v0.1)

- `policies` = `Dataset.to_frame()`: `policy_id` (int64, 1…n), the features
  of §4 in the order of `portfolio.FEATURES`, `aux_01`…`aux_k`, `exposure`
  (float64), `claim_count` (int64), with a fresh `RangeIndex`.
- `truth` = `Task.truth(on)`: `policy_id` (int64) and `lambda_true` (float64),
  one row per policy of `on`, in its order. Never part of `X`. v0.2 adds
  `mu_true` and `pp_true`, and the claims table `Dataset.claims` (§10.5);
  v0.3 adds `Dataset.start_date` and the claims column `claim_date`
  (§12.9).

`Task.data` returns a new, independent `Dataset` on every access; nothing
done to it, to split parts or to the tables above changes the task.
With a defect knob positive (v0.4), `Task.data`, the split parts and the
policies table hold the observed records, copies included, and the clean
data come from `Task.clean_data` and `policies_clean` (§13.8, §13.11).

### 6.1 Card

`Task.card()` returns a `Card` with the fields `schema_version`,
`insbench_version`, `numpy_version`, `level`, `n_policies`, `dgp_seed`,
`seed`, `knobs` (all resolved knobs), `feature_dag`, `world`
(`World.to_dict()`: `dgp_seed`, `n_ref`, `knobs`, `sd_eta`, `beta_0`,
`log_clip`, the parameters of each component (§5.2–5.4),
`linear_coefficients` (§8.4), `reference` (§5.6) and, since v0.2,
`severity` (§10.6)), `calibration`,
`data_license` and `disclaimer`.

`schema_version` (`card.SCHEMA_VERSION`, 1 in v0.1, 2 in v0.2, §10.6, 3 in
v0.3, §12.11, and 4 since v0.4, §13.11; D-060) is the first key of the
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
`list_levels()` and raise `NotImplementedError`. Level 3 is available since
v0.3 (§12.7), level 4 since v0.4 (§13.10).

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
and `Task.evaluate_pure_premium` (§10.7). On tasks with defects (v0.4) the
identity check does not compare exposure, and evaluation reads the clean
exposure, counts and truth of each row's policy: §13.8.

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
with p-value $\Pr(\chi^2_\text{df} > W)$ (D-018). The refusals of v0.3
(high-cardinality weights, drift) are in §12.6 and §12.8; v0.4 also refuses
a task with any defect knob > 0 (§13.9).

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
(statsmodels, log link, offset $\log e$). High-cardinality columns, the
sparse engine and `PoissonGLMM` (v0.3): §12.10. Missing and invalid values
and recorded exposure above 1 (v0.4): §13.9, which replaces the
`ValueError` on a missing value by rules that act only on defects.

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
the task's own features of its policies are used, not `on.X` (on tasks with
defects, v0.4: the clean features and the clean exposure, §13.8).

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

In v0.3 both classes stay on the ten base features: `vehicle_model` and
`postcode` belong to neither (§12.6, D-097).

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
  tuning (D-023). The v0.3 criteria use `dgp_seed` 2000–2019 (§12.12,
  D-090).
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
v0.3 adds the high-cardinality components to $\eta^\text{sev}$ (§12.6) and
inflation to `mu_true` (§12.8).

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
  `None`, `Dataset` validates it: exactly these three columns (in any
  order; v0.3 allows a fourth, `claim_date`, §12.9),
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
- v0.4: observed records and zero-claim copies with offset ids leave
  `Dataset` unchanged (ids stay unique); `truth(on)` gives one row per row of
  `on`: §13.7, §13.8.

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
Schema 3: §12.11; schema 4: §13.11.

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
  other numeric column of `X`; in v0.3 without the high-cardinality columns,
  §12.10, D-089). It predicts $\hat\mu$ for every policy.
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

On data with defects (v0.4), `GammaGLM`, `LightGBMTweedie` and `Null`
follow the defect rules of §13.9 (imputation instead of `ValueError`, the
exposure capped at 1), and `coefficient_recovery` refuses a task with any
defect knob > 0.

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
insbench` is the same program (D-070, D-081). The additions of v0.3 (new
columns, `postcodes.<ext>`) are in §12.11, those of v0.4 (observed records,
`policies_clean.<ext>`, integer CSV columns with missing values) in §13.11.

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
- **Severity coefficients** (D-179, owner-approved; decided on 2026-12-17).
  Level 0, in each of the 20 acceptance worlds (`dgp_seed` 1000–1019) and in
  each of 20 fresh worlds (`dgp_seed` 5000–5019), with `seed` = `dgp_seed`,
  1 000 000 policies and the training part of `split("random", 0.2)` (about
  45 000 training claims): `coefficient_recovery(task, target="severity")`
  gives a robust joint Wald p ≥ 0.001. The threshold is that of v0.2; the
  size was 200 000 policies until 2026-12-17. The size was changed after
  world 1015 failed at 200 000 policies (p = 1.06e-4), and the change is
  argued from the tuning worlds alone: on `dgp_seed` 0–199 the test rejects
  0.33 % of correct worlds at the 0.001 level at 200 000 policies (about
  9 000 training claims), so at least one of 20 correct worlds fails with
  probability about 6.5 %, and it has its nominal size at 1 000 000
  policies (0 of 200 worlds below 0.001; 0.10 % in 3 000 redraws of the
  amounts; D-071). The 1 000 000-policy portfolio of world 1015 contains its
  200 000 policies, so its result at the new size is accepted whatever it
  is; the worlds 5000–5019, registered by D-179 before any of them was
  generated and before world 1015 was run at the new size, are the
  independent check. The threshold, the size and both world lists do not
  change again (invariant 9): a failure at this size is reported as a failed
  criterion and investigated in the generator or the estimator.
- **Frequency unchanged.** The golden snapshots of v0.1 (`world_l*_d*.json`:
  features, exposure, claim counts, λ and the split) are byte-identical, and
  for each of the six new knobs a non-default value leaves the policies
  table, λ and the split unchanged.

Scores of the baselines for severity and pure premium are reported results
(`benchmarks/score_table.py --targets`), not criteria.

The criteria are implemented in `tests/test_acceptance.py` with those of §9
(marked slow); besides `PoissonGLM` it fits `GammaGLM` at level 0 and scores
`Null` and `Oracle` for all three targets at every level; about 75 s and
1.2 GB peak memory in v0.2. Result of v0.2: every criterion holds except
"Severity coefficients" at 200 000 policies, which holds in 19 of 20
worlds; `dgp_seed` 1015 has p = 1.06e-4 (D-071).

Since D-179 the criterion "Severity coefficients" has its own table at
1 000 000 policies (`SEVERITY_RECOVERY_N_POLICIES`; worlds
`ACCEPTANCE_WORLDS` and `FRESH_SEVERITY_WORLDS`) and two tests,
`test_level_0_severity_wald_p_value_at_least_0001_in_every_world`
(1000–1019) and
`test_level_0_severity_wald_p_value_at_least_0001_in_every_fresh_world`
(5000–5019); the threshold is `LEVEL_0_MIN_SEVERITY_WALD_P` = 0.001. The
200 000-policy table still reports the severity Wald p-value
(`sev wald_p`), as a number, not a criterion. One world at 1 000 000
policies takes about 1.2 s and 0.97 GiB peak resident memory (tuning worlds
0 and 1, measured in the design review of 2026-12-17). The benchmark tools refuse the reserved worlds 4000–4019,
5000–5019 and 10000–10999 as worlds and as sample seeds (D-157).

Result at 1 000 000 policies (D-179), the one run of 2026-12-17 at commit
`895f76a` (`pytest --runslow tests/test_acceptance.py -k severity_wald`, macOS
arm64, Python 3.12.15, numpy 2.5.3; 38 s and 1.36 GB peak resident memory
for both tests): both tests pass. In the acceptance worlds 1000–1019,
p ≥ 0.001 in 20 of 20; the smallest p is 0.0453 (world 1001); world 1015
has p = 0.331 (W = 42.29 on 39 df, 44 487 training claims). In the fresh
worlds 5000–5019, p ≥ 0.001 in 20 of 20; the smallest p is 0.0645 (world
5003). One p of the 40 is below 0.05, as expected under the null (about 2
of 40). Each world has 800 000 training policies and 43 987 to 45 049
claims; 0.9–1.0 s per world.

## 11. Open items

From v1.0 the status of every item below (answered, frozen, deferred to
1.x, post-1.0 or stale) is given in §14.12, one row per item in this order;
the items are kept as written, as the record of their stages.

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
  produce them needs a rule for deciles without expected claims. Since v0.4
  `evaluate` reads the clean exposure, never the recorded one (§13.8), and
  the exposure artefacts of §13.5 only enlarge the exposure, so v0.4 cannot
  produce either.
- Score is unbounded below and `gini_ratio` can be negative; whether
  leaderboards that average Scores need a floor (a presentation decision).
- `MAX_CONDITION` ($10^4$) is a degeneracy guard; lowering it to about
  $10^3$ would make it enforce the $10^{-10}$ reproducibility budget itself.
- Whether a positive subnormal `frailty_var` should be rejected by validation
  instead of being raised to the smallest normal float (§5.5).
- `n_noise_features` = 200 at 1 000 000 policies needs about 1.9 GB for
  sampling alone, so that `make_task` as a whole exceeds its 2 GB budget: lower the limit, store
  noise as float32 (changes data), or state that the budget applies to the
  level presets only. With `missing_rate` > 0 (v0.4) the observed `X`
  replaces every `aux_*` column (the `auxiliary` block, §13.6), which adds
  about 1.6 GB more there.
- `PoissonGAM` on a few thousand policies warns that the estimate may not
  exist in about a third of worlds; whether it should use fewer knots when
  there are few claims, and whether such a fit should report a NaN covariance
  so that coefficient recovery refuses it.
- Whether to add Python 3.15 to CI.
- v0.2: the acceptance criterion "Severity coefficients" (§10.10) failed in
  acceptance world 1015 at 200 000 policies (p = 1.06e-4, D-071). Decided
  on 2026-12-17 (D-179, owner-approved): it runs on 1 000 000 policies, in
  the worlds 1000–1019 and in the fresh worlds 5000–5019 (§10.10, §14.12).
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
- v0.3: none of the constants of D-091 has a source (calibration.md lists
  candidate sources):
  - Zipf exponent 1, the Webster allocation and the model count;
  - the copula ρ 0.95, the size tilt 0.5, the Matérn 3/2 family, the nugget
    0.1, `spatial_range` 0.15 and `n_postcodes` 2000;
  - the two weights;
  - the drift rates, κ and the inflation settings of §12.8 and §12.12.
- v0.3: the policy-weighted centring within the brand makes the size of a
  model's effect depend on its rank in distribution (§12.4; for B12 at 400
  models the sd of $z_\text{vm}$ is about 0.69 for rank 001 and 1.11 for
  rank 006, against 1 over the policies of $R$). Whether to centre with
  unweighted means within the brand, which departs from the policy-weighted
  convention, is an owner choice.
- v0.3: the vehicle model is independent of every other feature given the
  brand (no power band), and no interaction term involves a vehicle model
  or a postcode. Real tariffs have such interactions. Adding them to the
  whitelist would change level 2.
- v0.3: the hc effects of frequency and severity are independent draws
  (D-108). A correlated severity effect (sports cars) has no source.
- v0.3: L3.1 is a foregone conclusion at these cardinalities (the flat GLM
  loses about 0.7 of the Score, §12.12). It certifies learnability; L3.2
  carries the information.
- v0.3: the ceilings do not separate the hc structure (§12.6): level 3 is
  certified by L3.3 on $R$. Whether to add a public diagnostic, such as a
  ceiling with nested indicators of the hc features or an `additive_coarse`
  field, is an API change and an owner question.
- v0.3: `coefficient_recovery` on a task with hc columns at weight 0 includes
  up to about 2 400 sparse indicator columns with true value 0 (§12.6). The
  size of the Wald test there has not been measured. Whether to refuse such
  tasks as well.
- v0.3: `World.lambda_true` does not check nesting: a model under another
  brand, or a postcode outside the policy's region, still gets a λ (§12.4,
  §12.5). Whether to refuse inconsistent pairs with `ValueError`.
- v0.3: positive definiteness of the field rests on the nugget (§12.5).
  Spectral synthesis from the Matérn spectral density on the torus would be
  positive by construction (a periodised Matérn), would remove the
  `WorldError` guard, and would make the nugget a pure modelling choice.
- v0.3: `PoissonGLMM` costs about $p^3$ per outer iteration, and `eigvalsh`
  of the grid Laplacian takes about 10 s at the cap of 5 000 postcodes
  (§12.10); this cost is why `n_postcodes` is capped at 5000. Larger
  cardinalities would need block elimination or selected inversion. At the
  cap the smallest postcode expects about 8 policies of $R$, so a few
  postcodes can be absent from $R$, which is harmless (§12.3).
- v0.3: the drift criterion in `tests/test_acceptance.py` takes about
  45 min, and `PoissonGAM` peaks at about 4 GB, so `pytest --runslow` would
  exceed the nightly CI timeout of 60 min and the 1.2 GB of the v0.2
  acceptance run. Options: raise the timeout, give the drift module its own
  marker and job, or run its fits in worker processes.
- v0.3: cards of schema 2 are refused although v0.3 at the default knobs
  reproduces v0.2 bit for bit. A lossless upgrade that fills the eight
  defaults (an amendment of D-060) is possible.
- v0.3: the drift tuning rule (§12.12) screens with a threshold of 0.02 and
  confirms at 4 sd of the paired difference. Both numbers are provisional
  (D-091); the tuning run kept them, and when the listed $\kappa$ candidates
  were exhausted the list was continued instead (D-125).
- v0.3: $\kappa = -0.12$ (D-107, D-125) is a strong stress trend: at
  `concept_drift` 1 the frequency level falls to $e^{-0.12 \cdot 6} \approx
  0.49$ of its start over the horizon. It comes from a continuation of the
  pre-registered candidate list after the list was exhausted, and it is not
  a calibrated trend. The owner is asked to confirm it in the stage report.
- v0.3: the drift tuning rule measures the sd of the paired Score difference
  on `dgp_seed` 0 with `seed` 1–20, a departure from "seed 0 only" (D-090):
  worlds that share `seed` 0 share their portfolio (D-058) and cannot
  measure sample noise. These are neither acceptance worlds nor acceptance
  seeds. The owner has to confirm this reading of D-090 (D-107).
- v0.3: the overview says that features are sampled "without copulas"; the
  postcode is drawn by a Gaussian copula construction on the latent normal
  of `density` (D-095), which §12.5 reads as a fixed conditional
  distribution in the DAG. The owner is asked to confirm this reading or to
  amend the overview's sentence.
- v0.3: `LightGBMPoisson`'s Score at level 3 depends on the encoding of the
  hc features as integer codes in category order (§12.10). The code order
  is arbitrary in principle, so the ranking at level 3 is a result about
  that encoding, not about the model class.
- v0.3: $\xi = \zeta = 1$ are stress settings, not realistic trends, and
  `target_freq`, $s$, `target_sev` and the reference statistics describe the
  portfolio at `ORIGIN` (the start of the window), not the drifting
  portfolio. Whether to anchor them at mid-window instead (owner).
- v0.3: under concept drift $s$ holds exactly on $R$ at $\tau = 0$ and
  $\tau = T$, and `target_freq` at $\tau = 0$ (at $T$ the exposure-weighted
  $R$-mean is $\texttt{target\_freq}\,e^{\kappa\zeta T}$); between them the
  sd of $\log\lambda$ dips to
  $s\sqrt{(1 + c_\text{end})/2}$ and the $R$-mean has a Jensen term (both
  stored in the card).
- v0.3: the unimodality of the driver-age valley under concept drift is
  empirical, not guaranteed by construction.
- v0.3: renewals and cancellations are deferred (D-087); the overview's
  exposure row ("cancellations and dates from v0.3") and the sentence of
  D-021 on exposure depending on features in v0.3 need amending. Only
  oracle-safe forms are possible (fresh frailty per period, no claim-driven
  feature, no holder id; a cancellation hazard depending on $x$ and $\tau$
  only). v0.4 defers both again (D-128); their recorded designs are the v0.4
  items on cancellations and renewals below.
- v0.3: years are 365 days and leap days are labels (a 365-day policy that
  starts on 2024-01-01 ends on 2024-12-30); whether a calendar-exact
  convention is wanted.
- v0.3: no severity concept drift (owner); whether a later stage adds it
  (v0.4 does not).
- v0.3: the out-of-time split is by underwriting cohort; a split by calendar
  exposure (cutting periods at a date) would change exposure and dataset
  identity and is not offered.
- v0.3: no baseline uses the date, so the drift criterion measures
  extrapolation of the training period; whether a time-aware reported
  baseline (for example a GLM with a date trend) is wanted.
- v0.3: the overview sentence "the split is deterministic through the stream
  `split`" holds for `"random"` only; `"out_of_time"` uses no stream.
- v0.3: the sparse engine's results differ from the statsmodels path in the
  semantics of rank deficiency (dependent columns 0 with NaN rows, not a
  minimum-norm solution and a wholly NaN covariance) and in the truncated
  zero-claim warning (D-099 amends D-045); whether all Poisson regressions
  move to the sparse engine later (it would change level 0–2 results in the
  last digits).
- v0.3: the Leroux prior cannot represent a smooth field plus a nugget (its
  $\lambda_n$ bound is active on smooth fields); a BYM-type model with two
  effects per postcode is the alternative (doubles the postcode columns).
- v0.3: the severity truth has hc components (D-108) but no severity baseline
  models them (`GammaGLM` ignores the columns, no penalised gamma model);
  whether a later stage adds one (v0.4 does not).
- v0.3: the claim date is the day of the claim time, but the amount is
  inflated at the exact time within that day (§12.8), so an amount is not a
  function of the published date alone; the difference is below
  $\iota/365$ in log.
- v0.3: the reference of a flat hc block is chosen among the levels with
  training claims (§12.10), so it depends on the claims of the training
  part, not on exposure alone.
- v0.4: **cancellations, recorded design** (deferred again, D-128, which
  amends D-087 in timing only; exact, not implemented; source: the renewals
  design of v0.4 and its critique). If adopted later:
  - *What it is.* A mid-term cancellation belongs to the clean DGP, not to
    the observation layer: the policy is not covered after the cancellation
    day, later claims do not exist, and the true exposure is $e^c =
    D^c/365$. The scheduled term $D$ stays the §4.5 draw (the contractual
    term); the hazard models early termination. An unrecorded cancellation
    (recorded $\tilde e = D/365$ while the truth is $e^c$) would then be an
    exposure artefact of §13.5, which needs the scheduled days.
  - *Knob.* `cancellation_rate` $\omega \in [0, 1]$, the mean annual hazard
    under $\mathcal P$ at $d = 1$ (the feature law of $R$), default 0,
    override-only and off at level 4 (the overview's level 4 does not list
    it). The name is easy to misread ($\omega = 0.15$ cancels about 7.8 % of
    the policies at level 2): an owner question is whether to call it
    `cancellation_hazard`, or to define it as the probability under that law
    that a full-year policy is cancelled within its term.
  - *Hazard.* $h_i = \omega\exp(g(x_i) - c_g)$ with
    $$g(x) = \gamma_A \frac{A - 45.58}{14.27} + \gamma_B
    \frac{\log(\mathrm{BM}/100) + 0.5778}{0.1987} + \gamma_V \frac{V -
    6.680}{5.593}$$
    (population constants, four significant digits) and $c_g =
    \log\mathbb E[e^{g}]$ by exact summation over that law,
    $\log\sum_{a,\mathrm{bm}} P(a, \mathrm{bm})\,e^{g_{AB}} +
    \log\sum_v P(v)\,e^{g_V}$ (vehicle age is independent of age and
    bonus-malus at $d = 1$), so $\omega$ is the population-mean hazard.
    $\gamma_A = -0.30$ and $\gamma_B = +0.20$ *(prov.)*. **$\gamma_V \le
    0$**: in freMTPL2 the exposure rises with vehicle age (mean exposure
    0.289 at vehicle age 0, 0.532 at 3–4 years and 0.618 at 21 years and
    more; full-year share 0.007 against 0.38; D-132), so the design's
    $\gamma_V = +0.15$ is rejected. The design's $c_g = 0.11835$ holds for
    $\gamma = (-0.30, 0.20, 0.15)$ only and must be recomputed for the
    adopted γ. Density, the hc features, the noise features and the dates
    are not used; a hazard in λ would make the exposure depend on
    `dgp_seed` (rejected), and a trend in τ would end the out-of-time
    placebo at the default drift knobs.
  - *Draw.* Stream `exposure/cancel`, a new sub-stream of the existing
    sample root `exposure` (no new root), one `random(n)` draw, created only
    when $\omega > 0$; $E_i = -\operatorname{log1p}(-u_i)$.
  - *Cancelled days, division-free.* Policy $i$ is cancelled iff $365\,E_i <
    h_i\,(D_i - 1)$ (two IEEE products; false when $h_i = 0$, which a
    subnormal $\omega$ gives). Then $D^c_i = \min(D_i - 1,\ 1 + \lfloor
    365E_i / h_i \rfloor)$; otherwise $D^c_i = D_i$. A one-day policy is
    never cancelled; $1 \le D^c_i \le D_i$; no division by zero or cast of
    an infinity occurs under `filterwarnings = error`; $D^c$ decreases in
    $\omega$ for a fixed $u$; the rule is prefix-stable. $D^c$ is the floor
    of a transcendental result: a cross-platform last-bit difference flips
    it only within a few ulps of an integer, about $10^{-7}$ per $10^6$
    policies, the class of the drifted driver age; golden tests pin it.
  - *Claims by thinning* (a step 10a). Counts, claim offsets $o_m$, times
    and amounts are drawn on the scheduled period exactly as in v0.3; a
    claim is kept iff $o_m < D^c_{i(m)}$ (integer comparison); `claim_id` is
    renumbered $1..M^c$; dropped claims are not stored. Exact: $D^c_i$ is a
    function of $(x_i, u_i)$, independent of $\Theta_i$ and of the claim
    draws, and a Poisson process restricted to $[\tau_i, \tau_i + e^c_i)$ is
    a Poisson process with the same intensity, so $N_i \mid x_i, k_i,
    D^c_i, \Theta_i \sim \text{Poisson}(\Theta_i e^c_i
    \lambda_\text{period}(x_i, \tau_i, e^c_i))$ and the kept times have the
    §12.8 law on the cancelled period. The identities of §8.1 and §10.7
    hold, claims pair across $\omega$ (nested), and every output is
    bit-identical at $\omega = 0$. Drawing the counts on $e^c$ directly is
    also exact but loses the pairing of the claims across $\omega$ (numpy's
    Poisson sampler consumes a variable number of uniforms). Claim-driven
    cancellation is informative censoring and is excluded.
  - *Truth on the cancelled period.* `lambda_true` $=
    \lambda_\text{period}(x, \tau, e^c)$ and `mu_true` $=$ `mu_period` at
    $e^c$ for cancelled policies (`numpy.where`, so others keep the v0.3
    values bit for bit); at $\zeta = r = 0$ nothing changes.
  - *$R$ is not cancelled* (D-056): the truth function does not depend on
    $\omega$, `target_freq` holds on $R$, and the portfolio frequency is
    lower because riskier policies are cancelled more.
  - *Exposure then depends on the features*: this amends D-021, D-087 and
    the overview's exposure row (owner). At $\omega > 0$ the card's
    `feature_dag` entry of `exposure` must list the parents `driver_age`,
    `bonus_malus`, `vehicle_age` and the composed definition; at $\omega =
    0$ it stays the v0.3 entry. The world test adds `{"cancellation_rate":
    ...}` to the parametrisation of
    `tests/test_world.py::test_world_does_not_depend_on_the_portfolio_knobs`
    rather than comparing `World.to_dict()` (which holds the knobs).
  - *What it tests, and why it waits.* Only a model that ignores the
    exposure, or a binary any-claim target, is biased by feature-dependent
    exposure. An unweighted $N/e$ regression is not: at $\zeta = 0$,
    $\mathbb E[N/e^c \mid x] = \lambda(x)$ for any exposure law that depends
    on $x$ only (the design's claim to the contrary is corrected). With the
    design's γ at $\omega = 0.15$ the Score loss of an exposure-ignoring
    model is about 0.004 (level 2, `dgp_seed` 0), below the Score noise of
    about 0.01, so the knob would test nothing at that setting; and a hazard
    cannot produce freMTPL2's exposure pattern of new business.
  - *The inception alternative.* freMTPL2's strongest exposure pattern by
    vehicle age (a full-year share of 0.007 at vehicle age 0) is new
    business starting within the year, not cancellation. A
    feature-dependent full-year probability models it: full iff
    $u^\text{full}_i < p(x_i)$ with $\operatorname{logit} p(x) =
    \operatorname{logit}(\texttt{full\_year\_share}) + \gamma\cdot z(x)$
    ($p(x)$ = `full_year_share` when that is 0 or 1), on the existing
    `exposure/full` uniform. It is oracle-safe ($x$ and an independent
    uniform), needs no stream, is bit-identical at γ = 0 and keeps the mean
    exposure controllable, but it loses the claim-by-claim pairing (the
    counts reshuffle). The owner may prefer it to the hazard, or want both.
  - *Tests to write then:* Monte Carlo exactness at a strong setting; the
    cancelled share by binned $D$ (365 and deciles of the partial terms)
    with exact binomial tails; a placebo of the cancelled share by start
    year (χ²); $\omega$ = 5e-324 and $u = 0$ cases; goldens
    `cancellation_l{0,3}.json` and `cancellation_l{0,3}_drift.json` in
    `test_golden_cancellation.py`; calibration and realism rows for γ,
    $\omega$ and the achieved cancelled share.
- v0.4: **renewals, recorded analysis** (deferred to a post-1.0
  experience-rating track, D-128).
  - *Condition and lemma.* Let $\mathcal O$ be all observables of the
    task, with $(x_r, k_r, D_r)$ those of row $r$. If (C1) $\mathcal O$ is
    generated without reference to any claim or to Θ, (C2) the pairs
    $(N_r, S_r)$ are independent across rows given $\mathcal O$, and (C3)
    $\mathbb E[N_r \mid \mathcal O] = e_r\lambda_r$ and $\mathbb E[S_r \mid
    \mathcal O] = e_r\lambda_r\,\texttt{mu\_true}_r$ with the truth a
    function of $(x_r, k_r, D_r)$, then for any split that is a function of
    $\mathcal O$ and independent randomness, and any prediction measurable
    in $(\mathcal O, N_\text{train}, S_\text{train}, U)$ ($U$ independent
    randomness), $\mathbb E[d(N_r, e_r\hat\lambda_r) - d(N_r, e_r\lambda_r)
    \mid \mathcal O, N_\text{train}, S_\text{train}, U] = 2e_r
    h(\lambda_r, \hat\lambda_r)$ (and likewise §10.7). *Proof:* the
    deviance difference is affine in $N_r$; by (C2) and (C3) its conditional
    mean is that at $N_r = e_r\lambda_r$. ∎ The lemma is a sufficient
    condition, not a necessary one. (C3) carries the proof; (C1) is the
    constructive rule that makes (C3) hold. v0.4's defects satisfy (C1)–(C3)
    (§13.3).
  - *Fresh Θ per period, deterministic ageing, with or without a holder id
    (forms i, ii).* (C1)–(C3) hold, so the oracle is exact under every
    split, and a model gains nothing in expectation from the holder
    structure. "No holder id" is not achievable anyway: `density` and
    `aux_*` are exact float64 draws, unique per holder, and ageing keeps
    them (at level 3 the hc labels link rows too). The structure adds panel
    correlation of the features and no predictive signal.
  - *Claim-driven bonus-malus with fresh Θ (form iii) breaks (C1).*
    $\mathbb E[N_{h,t} \mid x_{h,t}, \mathcal F_{t-1}] = e\lambda(x_{h,t})$
    still holds, but the next period's bonus-malus reveals $N_{h,t}$. Under
    a random split row $t+1$ can train on a function of a test claim; under
    an out-of-time or holder-grouped split a transductive model links rows
    through `density` and reads the claim from the bonus-malus step, beating
    the oracle in observed deviance while Excess calls it worse. It also
    makes `X` depend on the claims, hence on `dgp_seed`, and turns the
    bonus-malus effect into causal contagion. D-087's ban is therefore
    necessary, not stricter than needed.
  - *Persistent Θ per holder (form iv) breaks (C2)*: within a holder
    $\operatorname{Cov}(N_{h,s}, N_{h,t} \mid \mathcal O) = e_se_t
    \lambda_s\lambda_t\varphi > 0$. The oracle stays exact only under a
    holder-grouped split, which shows no history at test time, so it cannot
    benchmark experience rating. If renewals arrive with a persistent
    holder Θ, the split's grouping unit becomes the holder, not the policy;
    a duplicate (§13.7) must then copy a row (the same period), never
    another period of the holder, and follow the holder in the split.
  - *The credibility oracle has a closed form for the frequency.* With
    $\Theta_h \sim \text{Gamma}$, mean 1 and variance $\varphi$, the
    posterior given the past is $\text{Gamma}(1/\varphi + \sum_{s<t}
    N_{h,s},\ 1/\varphi + \sum_{s<t} e_s\lambda_s)$, so
    $$\mathbb E[N_{h,t} \mid x, N_{h,<t}] = e_t\lambda_t\,\frac{1/\varphi +
    \sum_{s<t} N_{h,s}}{1/\varphi + \sum_{s<t} e_s\lambda_s}.$$
    There is no closed form for the severity when `freq_sev_dependence` ≠ 0
    and past amounts are observed (they carry information on Θ through
    $\Theta^{\rho}$ with $\rho$ = `freq_sev_dependence`, and the posterior
    is no longer gamma). The oracle is valid only under a split in which no
    observable depends on a future claim (out of time by period), and it
    makes the truth depend on observed claims. Size (design probe, λ = 0.1,
    φ = 0.3, full-year past periods): the credibility predictor gains
    0.0008, 0.0016 and 0.0030 per year of exposure in observed deviance over
    λ with 1, 2 and 4 past years.
  - *Note to D-087* (recorded as a note, not an amendment of the
    owner-approved text): its remark that a truth defined as the conditional
    mean given the observed history has "no closed form" does not hold for
    the frequency with a gamma frailty; the other half of the remark (such a
    truth depends on the split, through what is observed) stands.
  - *Generation record*, if form (i) or (ii) is ever wanted: `n_policies`
    counts rows (policy periods); holder-major order truncated at $n$ rows,
    with holder-level draws indexed by holder and row-level draws by row, so
    an $m$-row task is the row prefix of an $n$-row task and $T_h = 1$
    reproduces v0.3; periods before the last are 365 days and the last takes
    the §4.5 draw; $T_h$ from one uniform per holder; window censoring $T_h
    \le 1 + \lfloor(1825 - k_{h,1})/365\rfloor$; start days are then no
    longer uniform (3.36 times the year-1 volume in year 5 at a constant
    renewal probability 0.8), so the out-of-time test part is mostly
    renewals; covariate drift transports the first period only; a holder id
    would be a `Dataset` field outside `X`. An appended renewal block is
    rejected (not a row prefix).
- v0.4: no ceiling of the observed data; the class ceilings stay clean
  (§13.8). The *observed additive ceiling* (the additive class of §8.7 on
  $\tilde x$, with "missing" as one more value of each feature and knots
  from the valid observed values) was dropped from the tuning screen. On
  level 2 (`dgp_seed` 0–2, `seed` 0, per-cell MCAR on the nine truth
  features) additive minus observed additive was 0.0033–0.0041,
  0.0130–0.0139 and 0.0214–0.0224 at rates 0.01, 0.03 and 0.05 (about 0.43
  times the rate). A computable *missing-data ceiling* exists, the Score of
  $\mathbb E[\lambda \mid x_\text{obs}, M] = \sum_{x_\text{mis}}
  \lambda(x_\text{obs}, x_\text{mis})\, \Pr(x_\text{mis} \mid x_\text{obs})\,
  \pi(M \mid x) / \text{norm}$, with every factor known (the DAG
  conditionals and the mask probabilities of §13.6): the discrete blocks can
  be enumerated (the vehicle block has about 13 000 cells, fewer given the
  observed age) and density needs a one-dimensional quadrature given the
  region, on a subsample of the test part. Errors would add the known error
  channel $\Pr(\tilde x \mid x)$ of §13.4. Whether to offer either as a
  diagnostic is open.
- v0.4: claim-level defects (amount typos, wrong claim dates, duplicated
  claim rows, counts that disagree with the claims table) are not in v0.4.
  They would need a knob of their own (for example `amount_error_rate`, with
  the severity still evaluated on the clean amounts); duplicated claim rows
  and inconsistent counts break the `Dataset` contract.
- v0.4: malformed labels (case or spelling variants, a label outside the
  category list, an object dtype) are not generated: they test string
  normalisation, and the baselines refuse them.
- v0.4: gross keying typos (transposed, doubled or dropped digits that
  leave the logical range) were an owner option not taken (D-137). They
  dominate log-linear models through extrapolation, so a later stress form
  would need its own knob or share.
- v0.4: exposure artefacts only enlarge the exposure. Shrinking forms
  (rounding down, zero exposure, an unrecorded cancellation recorded with
  the scheduled term) would put claim dates outside the recorded period;
  they need a relaxed period check of `Dataset` and a rule for zero exposure
  (see also the item on λ = 0 and zero exposure above).
- v0.4: `full_term` has no source and carries most of the recorded excess
  exposure ($\mathbb E[\tilde D - D] \approx 101.85\,\varepsilon$ days at
  `full_year_share` 0.25, §13.5), while $\varepsilon$ is matched on the
  share of records above 1 only. Matching the excess exposure mass as well
  would need another form mix.
- v0.4: missingness driven by λ (MNAR on λ) is not offered. It would be
  oracle-safe, but its rate would be calibrated on $R$ (a `dgp_seed`
  dependence of a sample-side defect, so the observed data would depend on
  `dgp_seed`), the missingness indicator would become a world-specific proxy
  of λ, and it would add a fourth value of `missing_mechanism`. Masks driven
  by the outcome, the frailty or the amounts break the oracle (§13.3).
- v0.4: provisional constants without a source (D-132, extending D-091):
  the MAR weights 1/3 and the MAR directions, $\kappa_\text{M} = 0.8$ and
  the MNAR directions; equal rates for every block (block multipliers with
  mean 1 would need a source and a smaller range of $p$); the equal shares
  of the error forms, of the two directions of a wrong level and of the two
  exposure forms; the defaults 100 and 0; the density factor 100;
  `full_term`; every level-4 value (§13.10) and the tuning thresholds (the
  ±20 % screen band, the 4-sd rule, the steps and the caps).
  The sourced constants are the freMTPL2 aggregates of D-132, cited in
  `calibration.md` with the OpenML id (41214) and the exact filter of each
  (the data are never committed): the share of exposure above 1 and its mean
  excess (they set the overlap range 1..83 and `exposure_error_rate` at
  level 4), the duplicate shares and the 1.37 % bound (`duplicate_rate` at
  level 4), the sentinel spikes at 99/100, the bonus-malus = 100 share, and
  the exposure patterns by vehicle age (for the deferred cancellations).
- v0.4: missing rates are exact in expectation only at `covariate_drift` 0
  (§13.6): under covariate drift the realised MAR and MNAR shares move away
  from `missing_rate` (up to about +3.4 % and −6 % relative at $\xi = 1$ in
  a design probe); the card reports the achieved shares. Whether to anchor
  the population tables at mid-window instead, like the v0.3 item on
  `target_freq`.
- v0.4: MAR reads the clean anchors, so with `error_rate` > 0 it is "MAR
  given the clean anchors", not MAR in the observed data. Reading the
  recorded anchors instead would make the rate exact only at `error_rate`
  0.
- v0.4: the `history` block (a missing bonus-malus) is the weakest realism
  case: a missing claims history is usually recorded as the default 100,
  which the errors of §13.4 model. Keeping it is provisional; dropping it
  is an owner option.
- v0.4: the mid-rank tables of §13.6 can differ in the last bit across
  platforms, which flips a mask cell with a probability of about $10^{-9}$
  per task (the inverse-CDF class); golden tests pin the masks.
- v0.4: errors and duplicates do not depend on the features (no source for
  such patterns). Copy ids reveal the duplicates (`policy_id` ≥ $10^9$), and
  identical `X`, exposure and start date next to the original reveal them in
  any scheme: the duplicates test deduplication hygiene, not estimation.
  Copies are adjacent to their originals, the only prefix-stable placement,
  although real twins need not be. Options for a later stage: *re-keyed
  copies* (a separate observed key mapped to the policy internally, the
  split grouped by the hidden policy and the test part holding originals;
  oracle-safe, the trap a real pipeline falls into, at the cost of a second
  id space; owner); the *exact copy with its claims* (the cross-validation
  leak trap; freMTPL2 supports it only up to δ ≈ 0.001, so a stress
  option); near-duplicates with their own errors.
- v0.4: silent imputation (D-127) removes the v0.3 guard against an
  accidental NaN: a user who passes NaN by mistake gets predictions instead
  of a `ValueError`. A strict option would be a public API change (owner).
- v0.4: no `Task.defects`. If added, it should be computed by comparison
  with `Task.clean_data` (missing ⇔ NaN; error ⇔ observed ≠ clean; artefact
  ⇔ $\tilde e \ne e$), which works for any dataset of the task, resamples
  included.
- v0.4: cards of schema 3 are refused although v0.4 with the defect knobs
  at 0 reproduces v0.3 bit for bit. A lossless upgrade (fill the five
  defaults, `corruption` `None`, `achieved["observed"]` `None`; an amendment
  of D-060) is possible, as for schema 2.
- v0.4: the frequency check of §13.12 is close to a tautology (it compares
  $\sum N/\sum e$ with $\sum e\lambda/\sum e$). A check of β₀ at level 4
  would compare the $\tau = 0$ truth on $R$ with `target_freq`.
- v0.4: L4.2 for `GammaGLM` may need the rate increases of the tuning rule:
  its drops were about 4 noise sds in the design probes with the anchors
  observed, so the caps (0.10, 0.05) may be reached, and then the owner is
  asked (D-140).
- v0.4: citations quoted from memory in the v0.4 designs are to be checked
  before they enter `calibration.md` or the docs: Schouten (2018), Jones
  (1996), Noll, Salzmann and Wüthrich (2018), and Mayer, Meier and
  Wüthrich ("SHAP for actuaries", grouped splits on freMTPL2).

## 12. Complex features and time (v0.3)

This section is the specification of v0.3. It extends §1–§10 and overrides
them where they disagree; §12.12 is its acceptance protocol, and its open
items are the entries marked v0.3 in §11. Owner decisions of 2026-12-15:

- two new nominal weight knobs for the vehicle-model and postcode effects,
  next to the unchanged three-entry `weights`. The reference sample gains the
  high-cardinality columns that the truth uses, which amends D-056 (D-084);
- the level-3 acceptance criteria (D-085);
- start dates and claim dates are always generated, outside `X`. Under
  concept drift or inflation, `lambda_true` is the expected annual frequency
  given the features and the policy's period (its average over the period)
  and `mu_true` the claim-weighted mean severity over the period. This
  amends hard invariant 4 (D-086);
- renewals and cancellations are deferred (D-087);
- a public `postcode_table` (D-088);
- `PoissonGLM` one-hot encodes the new columns (the flat GLM), there is a new
  `PoissonGLMM`, and `GammaGLM` stays unchanged (D-089);
- fresh acceptance worlds, `dgp_seed` 2000–2019 (D-090);
- constants without a source are provisional (D-091).

The other decisions of the stage are D-092 to D-108.

**Deferred:**

- renewals and cancellations: every row stays an independent policy period,
  and exposure stays the draw of §4.5 (D-087);
- concept drift of the severity: in v0.3 the severity drifts only through
  inflation and the covariate mix (§12.8);
- a link between vehicle model and vehicle power;
- interaction terms that involve vehicle models or postcodes;
- data defects and level 4 (v0.4, §13).

The defaults switch everything off: `n_vehicle_models` = `n_postcodes` = 0,
both new weights 0, and no drift or inflation. At the defaults every output
of v0.2 is unchanged except the additions the owner approved in D-086:

- unchanged, bit for bit: `X`, exposure, λ, `mu_true`, `pp_true`, the claim
  counts, the three v0.2 columns of the claims table, the amounts and the
  random split. Every existing golden file stays byte-identical, except
  `rng_raw_streams.json`, which gains entries for the new roots while its
  existing entries stay byte-identical (D-077, §12.11).
- added: the field `Dataset.start_date` (and the `start_date` column at the
  end of the policies table) and the `claim_date` column at the end of the
  claims table. They come from two new sample streams that no existing draw
  depends on.

The card changes layout (schema 3, §12.11) and `list_levels()` gains eight
columns; no data value changes.

Where §12 overrides earlier sections:

| Earlier text | Overridden by |
| --- | --- |
| hard invariant 4; §1 ($\lambda_i$ "given $x_i$"); §3 ("the truth is a deterministic function of the world and the features") | under concept drift or inflation the truth also depends on the policy's period (§12.8; D-086) |
| §2, stream map | §12.2 |
| §3, pipeline; §3.1, `"out_of_time"` | §12.3, §12.9 |
| §4, columns of `X`; the five couplings | §12.3 (vehicle model and postcode before `aux_*`); §12.5 (sixth coupling); §12.8 (covariate drift) |
| §5.5, linear predictor | §12.6 (five components) |
| §5.6, reference sample (D-056); `shares` | §12.3 (hc columns in $R$, D-084); §12.6 (five keys) |
| §5.7, §10.1, knobs | §12.1 |
| §6, §10.5, output tables; §6.1, §10.6, card; §10.9, command line | §12.9, §12.11 |
| §7, levels | §12.7 |
| §8.4, §10.8, coefficient recovery | §12.6, §12.8 |
| §8.6, §10.8, baselines | §12.10 |
| §8.7, ceilings | unchanged classes (§12.6, D-097) |
| §9, §10.10, acceptance | §12.12 (the v0.3 criteria; those of §9 and §10.10 still hold) |
| §10.3, true severity | §12.6 (hc components), §12.8 (inflation) |

**Notation.** The symbols of §1 keep their meaning. "hc" (high-cardinality)
refers to the columns `vehicle_model` and `postcode`. New symbols (local ones
are defined where they are used):

| Symbol | Meaning |
| --- | --- |
| $w_\text{vm}$, $w_\text{pc}$ | `vehicle_model_weight`, `postcode_weight`: nominal weights of the components `vehicle_model` and `postcode` (§12.6) |
| $z_\text{vm}$, $z_\text{pc}$ | the standardised components `vehicle_model` and `postcode` (§12.4, §12.5) |
| $\mathcal C$ | the components in combine order: `lin`, `nonlin`, `inter`, `vehicle_model`, `postcode` (§12.6) |
| $m_b$ | number of vehicle models of brand $b$ (§12.4) |
| $n_r$ | number of postcodes of region $r$ (§12.5) |
| $\rho_c$ | correlation of the postcode copula, 0.95 *(prov.)* (§12.5) |
| $\ell$, $\nu$ | `spatial_range` and the nugget of the random field (§12.5) |
| $g_p$ | value of the random field at postcode $p$ (§12.5) |
| $\xi$, $\zeta$, $r$ | `covariate_drift`, `concept_drift`, `inflation` (§12.8) |
| $\iota$ | $\operatorname{log1p}(r)$, the continuous inflation rate |
| $K$, $T$ | number of start days (1 826) and horizon in years (6) (§12.8) |
| $k_i$, $D_i$ | start day of policy $i$ (days since `ORIGIN`) and its days at risk (§4.5), so $e_i = D_i / 365$ |
| $\tau$, $\tau_i$ | calendar time in years of 365 days since `ORIGIN`; $\tau_i = k_i / 365$ |
| $\bar\tau$ | mean start time $\tau_i$ over the policies of a training part (§12.12) |
| $a_i$, $b_i$ | intercept and slope of $\log\lambda(x_i, \tau) = a_i + b_i\tau$ (§12.8) |
| $\kappa$ | level trend per year at $\zeta = 1$ (§12.8) |
| $\phi(z)$ | $\operatorname{expm1}(z)/z$ for $z \ne 0$, $\phi(0) = 1$ |
| $\lambda_m$, $\lambda_s$, $\lambda_n$ | penalties of `PoissonGLMM` (§12.10), not frequencies |

Letters with another meaning elsewhere: $\kappa$ is not the gamma shape of
§10.1, and $\kappa_s$ is the size tilt of §12.5; $\phi$ is neither an
interaction factor $\phi_{kj}$ of §5.4 nor the frailty variance $\varphi$;
$\rho$ alone stays `freq_sev_dependence` (§10.1); $r$ alone is the
inflation, while subscripts $r$ ($n_r$, $m_r$, $\pi_{r,j}$, $t_{r,j}$) and
$r(i)$, $r(p)$ denote regions as in §4; in §12.4 and §12.5, $n$ is the
number of vehicle models or of postcodes, as stated there.

### 12.1 Knobs (v0.3) and validation

Eight knobs are appended to `KNOB_NAMES` after `freq_sev_dependence`, in this
order (D-092). Each has a default that switches it off. The presets of
levels 0–2 use these defaults, so their resolved knobs gain eight keys and
nothing else changes.

| Knob | Default | Valid values | Kind | Meaning |
| --- | --- | --- | --- | --- |
| `n_vehicle_models` | 0 | 0 (off) or an integer in 24 … 2000 | portfolio; truth when `vehicle_model_weight` > 0 | number of vehicle models over the 12 brands; adds the column `vehicle_model` (§12.4) |
| `vehicle_model_weight` | 0.0 | $[0, 4]$ | truth | $w_\text{vm}$: nominal weight of the vehicle-model component (§12.6) |
| `n_postcodes` | 0 | 0 (off) or an integer in 200 … 5000 | portfolio; truth when `postcode_weight` > 0 | number of postcodes; fixes the geometry and adds the column `postcode` (§12.5) |
| `spatial_range` | 0.15 *(prov.)* | $[0.02, 0.5]$ | truth | Matérn range $\ell$ in units of $\sqrt{\text{country area}}$ (§12.5) |
| `postcode_weight` | 0.0 | $[0, 4]$ | truth | $w_\text{pc}$: nominal weight of the postcode component (§12.6) |
| `covariate_drift` | 0.0 | $[0, 1]$ | portfolio | $\xi$ (§12.8) |
| `concept_drift` | 0.0 | $[0, 1]$ | truth | $\zeta$ (§12.8) |
| `inflation` | 0.0 | $[0, 1]$ | truth (severity) | $r$: annual claims inflation (§12.8) |

- **Coercion** follows §5.7. The two counts are integer knobs: they accept
  Python and numpy integers, and floats with an integral value (`1e3`). The
  six real knobs accept integers and floats. `bool`, strings, NaN and
  infinities are rejected. A value of the wrong kind raises `TypeError`; a
  value of the right kind outside its range raises `ValueError`. The message
  names both parts of a range with an "off" value, for example
  `n_vehicle_models must be 0 or an integer from 24 to 2000, got 23`.
- `spatial_range` is always validated and recorded in the card. It is used
  only when the postcode component is built (`postcode_weight` > 0), like
  `tail_alpha` in v0.2.
- **Cross-constraints** (`ValueError`, checked after those of §5.7 and §10.1,
  in this order):
  - `vehicle_model_weight` > 0 requires `n_vehicle_models` > 0;
  - `postcode_weight` > 0 requires `n_postcodes` > 0.

  A count > 0 with weight 0 is valid: the column is then a redundant feature
  (§12.3).
- **`weights`** stays the three-tuple (lin, nonlin, inter), whose sum must be
  within $10^{-9}$ of 1 (§5.7). The two new weights are nominal on the same
  scale and not part of that sum, so the five nominal weights sum to
  $1 + w_\text{vm} + w_\text{pc}$ (D-084). The overview's
  "$\sum_k w_k = 1$" is amended to the three base weights, and its knob table
  gains the two weights.
- **Order of the checks** (`resolve_knobs`, §5.7): level; type of
  `overrides` and of its keys; unknown keys; knobs of later versions; then the
  values in this order:
  1. the checks of §5.7 and §10.1;
  2. the six new real knobs, in knob order;
  3. the two counts;
  4. the two cross-constraints.
- **`FUTURE_KNOBS`** keeps only the four data-quality knobs of v0.4
  (`missing_rate`, `missing_mechanism`, `error_rate`, `duplicate_rate`).
  Examples that use a knob of a later version (doctests, CLI tests) switch
  from `inflation` to `missing_rate`. v0.4 empties `FUTURE_KNOBS` and adds
  five knobs (§13.1).
- **`list_levels()`** gains eight columns, after `freq_sev_dependence`:
  - the two counts use the `Int64` dtype and the other six `float64`;
  - row 3 holds the level-3 preset (§12.7) and `available` is True;
  - row 4 stays missing.

  `check_level(3)` returns 3, and level 4 raises `NotImplementedError` naming
  0.4 (until v0.4: §13.1, §13.10). `insbench levels` prints the new lines.
- **What the world depends on** (D-084). Among the new knobs, the truth
  function depends on these and on nothing else:
  - `vehicle_model_weight`, `postcode_weight`, `concept_drift` and
    `inflation`;
  - `spatial_range` when `postcode_weight` > 0;
  - `n_vehicle_models` when `vehicle_model_weight` > 0;
  - `n_postcodes` when `postcode_weight` > 0.

  $R$ depends only on `dgp_seed`, `n_ref`, and on `n_vehicle_models`
  (`n_postcodes`) when `vehicle_model_weight` (`postcode_weight`) > 0
  (§12.3); the values of the weights, $\zeta$ and $r$ do not change it.
  Neither the truth nor $R$ depends on `dependence_strength`,
  `full_year_share`, `covariate_drift`, or a count whose weight is 0. Those
  knobs change only the portfolio.

### 12.2 Streams (v0.3)

New roots are appended to `insbench.rng.STREAMS` in this order (D-093):

- world roots: `highcard`, `sev_highcard`, `spatial`, `sev_spatial`,
  `drift_lin`, `drift_nonlin`, `drift_inter`;
- sample roots: `timeline`, `claim_times`.

Sub-streams need no registry entry. The crc32 collision test covers the new
roots and every new sub-name (`vehicle_model`, `postcode`, `couple_postcode`,
`ghost_density`, `b01`…`b12`, `field`, `start`).

| Stream | Domain | Draws, in order | When | Used for |
| --- | --- | --- | --- | --- |
| `features/vehicle_model` | sample | 1 uniform per policy (`random(n)`) | `n_vehicle_models` > 0 | model within the brand (§12.4) |
| `features/postcode` | sample | 1 standard normal per policy | `n_postcodes` > 0 | $\varepsilon$ of the postcode copula (§12.5) |
| `features/couple_postcode` | sample | 1 uniform per policy | `n_postcodes` > 0 and $0 < d < 1$ | coupling indicator of `postcode` (§12.5) |
| `features/ghost_density` | sample | 1 standard normal per policy | `n_postcodes` > 0 and $d < 1$ | ghost density position $Z'$ (§12.5) |
| `ref/vehicle_model` | world | as `features/vehicle_model`, $n_R$ policies | `vehicle_model_weight` > 0 | model column of $R$ |
| `ref/postcode` | world | as `features/postcode`, $n_R$ policies, at $d = 1$ | `postcode_weight` > 0 | postcode column of $R$ |
| `highcard/vehicle_model/b01` … `b12` | world | 1 standard normal per model of the brand (one `standard_normal(m_b)` each) | `vehicle_model_weight` > 0 | model draws $\chi$ (§12.4) |
| `sev_highcard/vehicle_model/b01` … `b12` | world | as `highcard/...` | `vehicle_model_weight` > 0 | severity model effects (§12.4) |
| `spatial/field` | world | one `standard_normal((M_a, M_b))` | `postcode_weight` > 0 | random field $g$ (§12.5) |
| `sev_spatial/field` | world | as `spatial/field` | `postcode_weight` > 0 | severity field (§12.5) |
| `drift_lin/<feature>` | world | as `lin/<feature>` | $\zeta > 0$ and $w_\text{lin} > 0$ | drift world (§12.8) |
| `drift_nonlin/<feature>`, `drift_nonlin/steps_<feature>` | world | as `nonlin/...` | $\zeta > 0$ and $w_\text{nonlin} > 0$ (steps: $q > 0$) | drift world (§12.8) |
| `drift_inter/term_<kk>` | world | as `inter/term_<kk>`, for the terms that the base world selected | $\zeta > 0$ and $w_\text{inter} > 0$ | drift world (§12.8); no `drift_inter/pairs` or `triples` |
| `timeline/start` | sample | 1 uniform per policy | always | start day (§12.8) |
| `claim_times` | sample | 1 uniform per claim, length $M = \sum_i N_i$, in claim order | always | claim times and dates (§12.8) |

- A stream is created only when it is used (D-024). Every sample generator
  makes exactly one vectorised draw of length $n$, or $M$ for `claim_times`
  (§2). Each new world generator of §12.3–§12.5 makes one draw; the
  `drift_*` generators make the draws of their `lin`, `nonlin` and `inter`
  counterparts in the same order (§2).
- The 2-D field draw fills row-major: the first index runs along the `col`
  axis.
- No existing stream gains or loses a draw. Each new sub-stream is a fresh
  `SeedSequence` keyed by its own names. So:
  - at the default knobs only `timeline/start` and `claim_times` are used,
    and every v0.2 draw is unchanged (invariant 2, D-008);
  - for every new knob except `covariate_drift`, the ten base features,
    `aux_*`, exposure, Θ and the random split stay bit-identical;
  - `covariate_drift` > 0 transports the draws of `driver_age`,
    `vehicle_age`, `density` and `fuel` by the start day, so these features,
    their followers in the DAG and the odd noise features change (§12.8);
    exposure, `region`, the start dates, Θ and the random split stay
    bit-identical;
  - the truth changes when a new weight, `concept_drift` or `inflation` is
    positive (`inflation` changes only `mu_true`, `pp_true` and the
    amounts). §12.12 lists the checks.
- Each brand has its own model stream, and numpy's ziggurat fills
  sequentially. So raising `n_vehicle_models` keeps the first draws of every
  brand stream. It still changes the catalogue, the popularity tables, the
  centring on $R$ and therefore the data: no stability across values of
  `n_vehicle_models` is claimed.
- The hc components are shared by both ends of the concept drift (§12.8), so
  there are no drift streams for them.
- v0.4 adds only sub-streams of the sample root `corruption`, created only
  when a defect knob is positive (§13.2).

### 12.3 Pipeline, columns and the reference sample

```text
knobs + overrides ─validate─▶ world (dgp_seed) ─▶ start dates (seed) ─▶ portfolio (seed) ─▶ truth ─▶ claims (seed) ─▶ task ─▶ report
                               │                                          features, hc,        period   Θ, N, claim     splits   metrics vs
                               │                                          exposure             λ, μ     times, amounts          λ, μ, pp
                               └ R (with the hc columns of the truth), components, normalisation, β₀, severity world, drift world
```

`make_task` runs these steps. The order of draws matters only within a stream
(§2).

1. Validate (`resolve_knobs`, §12.1).
2. Build the world (`build_world`, `dgp_seed`):
   - $R$ (below);
   - the components `lin`, `nonlin`, `inter`, `vehicle_model` and `postcode`
     (each only at positive weight), η, $\operatorname{sd}_R(\eta)$, β₀ and
     the reference statistics (§12.6);
   - the severity world (§10.3, §12.6);
   - the concept-drift world when $\zeta > 0$ (§12.8).
3. Draw the start days (`timeline/start`, §12.8).
4. Draw the features of §4, with covariate drift when $\xi > 0$ (§12.8). Then
   draw `vehicle_model` (§12.4) and `postcode` (§12.5).
5. Draw the noise features (§4.4).
6. Draw the exposure (§4.5).
7. Compute `lambda_true`: the period average (§12.8), which is λ of §5.5 at
   $\zeta = 0$.
8. Draw Θ (`frailty`) and the counts (`claims`) (§5.5).
9. Compute `mu_true` and `pp_true` (§10.3, with the inflation factor of §12.8).
10. Draw the claim times and dates (`claim_times`, §12.8).
11. Draw the amounts (§10.4) and multiply them by the price index (§12.8).
12. Build `Dataset` and `Task`, with the start dates and the claim dates
    (§12.9). v0.4 adds step 13, the observation layer, and builds the `Task`
    after it (§13.3).

**Columns of `X`** (D-092):

- the ten features of `portfolio.FEATURES` (§4);
- then `vehicle_model`, iff `n_vehicle_models` > 0;
- then `postcode`, iff `n_postcodes` > 0;
- then `aux_01`…`aux_k`.

The ten base columns keep their positions for every knob value. The noise
features shift right by one place per hc column. `Dataset.to_frame()`
follows the same order and appends `start_date` after `claim_count`
(§12.9).

The two new columns are unordered pandas categoricals. Their category lists
depend on a knob: the catalogue of §12.4 and the labels of §12.5. pandas
chooses the code dtype (int8 for fewer than 127 categories, int16 from 127
to 32 766); no code may depend on it.

They form a new tuple `portfolio.HIGH_CARDINALITY_FEATURES` =
(`vehicle_model`, `postcode`) and enter none of `FEATURES`,
`NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `CATEGORIES` or
`DESIGN_COLUMNS`. Those define `lin`, the 39-column $X_\text{lin}$, the
classes of the ceilings and the card's linear coefficients, which all stay
as in v0.2.

**Redundant hc columns.** A column whose weight is 0 is a redundant feature,
like `aux_*` (D-092):

- it is present in `X`;
- no component reads it, it is absent from $R$, and the world neither
  requires nor validates it;
- a model has to learn to ignore it. The flat `PoissonGLM` one-hot encodes
  every hc column present in `X`, whatever its weight (§12.10).

Such a column costs nothing in the truth, and a task without the knob has
the same truth function.

**Reserved column.** `start_date` joins the names that `X` may not use
(`_RESERVED_COLUMNS`, §6). A `Dataset` whose `X` has a column of that name
raises `ValueError`. Dates are never columns of `X` (D-086, §12.9).

**Reference sample** (D-084, amending D-056; owner-approved).

- Base columns: $R$ keeps its ten base features and its exposure, drawn as in
  §5.6 from the unchanged `ref/<feature>` and `ref/exposure/...` streams at
  $d = 1$ and `full_year_share` 0.25. They are bit-identical to v0.2 for
  every knob value.
- hc columns: $R$ gains `vehicle_model` (stream `ref/vehicle_model`, §12.4)
  iff `vehicle_model_weight` > 0, and `postcode` (stream `ref/postcode`, at
  $d = 1$ with $R$'s own density draw, §12.5) iff `postcode_weight` > 0, in
  the order of `X`. A count whose weight is 0 adds nothing to $R$.
- Dependence: $R$ depends on `dgp_seed`, `n_ref`, and the counts that define
  the hc columns of the truth. It never depends on portfolio knobs.
- Signature: `reference_sample(dgp_seed, *, n_ref, n_vehicle_models=0,
  n_postcodes=0)`, internal. `World.reference_sample()` passes the world's
  counts, or 0 for a count whose weight is 0.
- A smaller $R$ is still a prefix of a larger one.
- $R$ has no noise features and no dates: it describes the start of the
  calendar window (§12.8).
- hc levels absent from $R$ are allowed. Every effect is defined for every
  level by the world's draws, not estimated on $R$. The check of §5.6 that
  every level of a categorical feature occurs in $R$ applies to the base
  features only.

### 12.4 Vehicle models

Decisions: D-094; the severity part is D-108. Notation: $n$ =
`n_vehicle_models` in this subsection.

**Catalogue.** The catalogue is fixed per value of `n_vehicle_models` = $n$
and is the same in every world (D-020). It is built by the internal
`portfolio.vehicle_model_catalogue(n)`, frozen and cached per $n$.

- Brand shares: $\pi_b \propto$ 12, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1 (§4.2).
- Models per brand, $m_b$, by Webster's method (Sainte-Laguë) with at least
  2 per brand *(prov.)*:
  1. start with $m_b = 2$ for every brand;
  2. give each of the remaining $n - 24$ models, one at a time, to the brand
     that maximises $\pi_b / (m_b + \frac12)$. Brand $b$ beats brand $c$ iff
     $\pi_b (2 m_c + 1) > \pi_c (2 m_b + 1)$ (integer arithmetic); a tie
     goes to the smaller $b$.

  The method is house-monotone (raising $n$ by 1 adds one model to one
  brand), but the data are not stable across $n$ (§12.2).
- Tests: a table test of the four rows below, and house-monotonicity spot
  checks. There is no sweep over every $n$.

| $n$ | $m_b$ (B01 … B12) |
| --- | --- |
| 24 | 2 each |
| 400 | 69 57 51 46 40 34 29 23 17 17 11 6 |
| 1000 | 171 143 129 114 100 86 71 57 43 43 29 14 |
| 2000 | 343 286 257 228 200 171 143 114 86 86 57 29 |

**Labels and order.**

- Label: `f"{brand}-{k:03d}"`, for example `B03-017`, where $k = 1..m_b$ is
  the popularity rank within the brand. The label reveals the brand, as make
  and model do in real data. It also reveals the rank, which carries no mean
  effect (see below).
- Category order: brand-major, then rank. Model $j$ (code $0..n-1$) has
  brand $b(j)$ and rank $k(j)$; the brand offset is $o_b = \sum_{c < b}
  m_c$, and code $= o_b + k - 1$.
- The first category, `B01-001`, is the most popular model of the most
  popular brand. Three digits suffice: $m_b \le 343$.

**Popularity within a brand** (Zipf exponent 1, `MODEL_ZIPF_EXPONENT`
*(prov.)*):

$$
p(k \mid b) = \frac{1/k}{H_{m_b}},
\qquad
H_m = \sum_{l=1}^{m} 1/l .
$$

- Table, in float64: $w_l = 1.0/l$, one sequential `cumsum`, and one division
  by the last partial sum: $C_b[k] = (\sum_{l \le k} w_l) / (\sum_{l \le m_b}
  w_l)$, $k = 1..m_b - 1$.
- No `exp`, `log` or `pow` is used, so the tables are bit-identical on every
  platform.
- Marginal: $\Pr(j) = \Pr(b(j))\, p(k(j) \mid b(j))$, with the exact brand
  marginal of §4, the same at every $d$ (%, B01 … B12): 17.28, 14.03, 12.55,
  11.14, 9.79, 8.47, 7.06, 5.73, 4.38, 4.50, 3.21, 1.86.
- At $n = 400$ the top 10 % of models hold 48 % of the policies (61 % at
  $n = 2000$), and `B01-001` holds 3.6 %.
- Expected training claims per model, at 160 000 training policies and
  $0.10 \times 0.5570 \times 160\,000 \approx 8\,912$ expected training
  claims:
  - $n = 400$: median 10.4, smallest 4.6; 13 models below 5 and 193 below 10;
  - $n = 2000$: median 1.5.

**Sampler** (`sample_vehicle_models`, inside `sample_features`, after the
ten base features, only when $n > 0$).

1. Draw $u_i \sim U[0, 1)$, one per policy, with one vectorised `random`
   draw from `features/vehicle_model`.
2. With $b = b(i)$ the brand of policy $i$, its rank is $q_i = 1 + \#\{l <
   m_b : C_b[l] \le u_i\}$ (`searchsorted(..., side="right")`, one call per
   brand), and its code is $o_b + q_i - 1$.

Properties:

- Policy $i$'s model depends only on $(u_i, b(i))$, so the column is
  prefix-stable.
- The comparisons are exact, so the column is bit-identical on every
  platform, given the brand.
- $R$ uses the same sampler with `ref/vehicle_model` (§12.3).

**Nesting and `dependence_strength`.** The model always follows the brand
the policy actually has. Nesting is a logical constraint, like `area` from
`density`, not a coupling:

- there is no coupling or ghost stream, and the five edges of D-055 are
  unchanged. A ghost brand would put a `B03-…` model under `B05`.
- With $d < 1$ a brand may follow a ghost power (§4); the model follows that
  brand.
- The model marginal is the same at every $d$, because the brand marginal
  is.
- $\operatorname{Cov}(g(\text{model}), h(\text{power})) =
  \operatorname{Cov}(\mathbb E[g \mid \text{brand}], h(\text{power}))$, which
  is proportional to $d$.
- Given the brand, the model is independent of every other feature. This
  includes covariate drift (§12.8): brands drift through power, and the
  popularity within a brand does not drift.

**Component `vehicle_model`** (`insbench/components/highcard.py`; built only
when $w_\text{vm} > 0$).

1. Draws: $\chi_{b,k} \sim N(0, 1)$, $k = 1..m_b$, one `standard_normal(m_b)`
   from `highcard/vehicle_model/b<bb>`, $bb = 01..12$. Write $\chi_j$ for the
   draw of model $j$.
2. Brand means on $R$ (policy-weighted, sums by `bincount` over the
   policies of $R$):

   $$
   \bar\chi_b = \frac{\sum_{i \in R:\, b(i) = b} \chi_{m(i)}}{\#\{i \in R : b(i) = b\}} .
   $$

3. Centred effects, for every model (also those absent from $R$): $\psi_j =
   \chi_j - \bar\chi_{b(j)}$.
4. Standardisation on $R$: $z_\text{vm}(x) = \big(\psi_{m(x)} -
   \operatorname{mean}_R \psi\big) / \operatorname{sd}_R \psi$, with the mean and
   the population sd taken over the policies of $R$.

So $z_\text{vm} = \operatorname{std}\operatorname{res}(\chi_\text{model} \mid
D_\text{brand})$: the D-063 rule applied to the model's parent.

- On $R$ it has mean 0 and sd 1, and its sum over the policies of each brand
  is 0 up to rounding. So it is orthogonal on $R$ to every function of the
  brand: the brand effects of `lin` (and of `inter`'s pair 6) keep their
  meaning, and $z_\text{vm}$ is the deviation within the brand.
- In the population it is uncorrelated with every function of the other
  features, up to the sampling error of the counts of $R$, because the model
  is independent of them given the brand.
- It has no saturation: the table is finite. `lin`'s level effects are not
  saturated either.
- **Rank dependence.** The centring is policy-weighted, so in distribution
  $\operatorname{Var}(\psi_{b,k}) \approx 1 - 2p_k + \sum_l p_l^2$ in units
  of the draws χ, with $p$ the popularity within the brand (the shares of
  $R$ in place of $p$, as a first approximation). Its policy-weighted mean is
  $1 - \sum_l p_l^2$ within a brand and $\sum_b \Pr(b)(1 - \sum_l
  p_{l|b}^2) \approx 0.905$ over all policies at 400 models, about
  $(\operatorname{sd}_R\psi)^2$. Popular models vary less: for B12 at 400
  models (6 models) the sd of $z_\text{vm}$ is about 0.69 for rank 001 and
  1.11 for rank 006 (of ψ: 0.66 and 1.05), against 1 over the policies of
  $R$. The mean effect of every rank is 0.
- Guards (§5.1): `WorldError` if $\operatorname{sd}_R \psi \le 10^{-4}$, or if
  $\psi$ keeps no more than $10^{-6}$ of the variance of $\chi_{m(i)}$ on $R$.
  Either would need every brand to have a single model with policies in
  $R$.
- Card: `world["components"]["vehicle_model"]` = `None`, or a dict with
  `target`, `n_vehicle_models`, `draws` ($\chi$, $n$ floats in category
  order), `brand_means` (12 floats), `mean` and `sd`. `from_dict` recomputes
  $z_\text{vm}$ with the same operations, bit for bit, and checks the length
  against the knob.

**Severity** (D-108, the D-065 principle). $z^\text{sev}_\text{vm}$ is built
the same way:

- from `sev_highcard/vehicle_model/b<bb>`, so it is independent of the
  frequency draws;
- with the same centring and standardisation over the policies of $R$;
- it enters $\eta^\text{sev}$ with $\sqrt{w_\text{vm}}$ (§12.6). It has no
  direction.
- The card block is the same, with `"target": "severity"`.

**Validation.** When $w_\text{vm} > 0$, the world requires the column
`vehicle_model` in `X` and validates it against the catalogue of its
`n_vehicle_models`, like `category_codes`: a categorical with exactly these
categories, or labels from the list. A missing value or a label outside the
list raises `ValueError`.

Nesting is not checked: a model whose label prefix differs from the
policy's brand still evaluates, as licence ≤ age − 18 is not checked (§4).
Task data are always nested. At weight 0 the column is not read.

**Cost** (1 000 000 policies, measured with the design's prototype):

- sampling: 45–50 ms, with a 20 MB peak, at 400 and at 2000 models;
- truth lookup: about 3 ms;
- the $z$ table: under 1 ms; the column of $R$: about 10 ms.

### 12.5 Postcodes and the spatial field

Decisions: D-095 (geometry, copula, coupling), D-096 (field), D-088
(public table), D-108 (severity). Notation: $n$ = `n_postcodes` in this
subsection, and $h = 1.0/\sqrt{n}$ (`1.0 / math.sqrt(n)`, correctly rounded operations).

**Geometry.** The geometry (`insbench/geography.py`) is a pure function of
$n$, the same in every world (D-020), built once per $n$ and cached.
Everything except the size thresholds is integer arithmetic plus a fixed
search order, so it is exact on every platform. The search order is part of
the data definition: changing it changes level-3 data.

1. **Country.** Sort the integer lattice cells $(a, b) \in \mathbb Z^2$ by
   the key $(a^2 + b^2, -b, a)$: distance first, then north first, then
   west first. The country is the first $n$ cells, a digital disc. This key
   is the *country order*.
   - Each cell is a postcode with `col` $= a$, `row` $= b$ and centre $x =
     a\,h$, $y = b\,h$ (east, north). Coordinates are in units of
     $\sqrt{\text{country area}}$ (the area is $n h^2 = 1$).
   - Neighbours: $|\Delta\text{col}| + |\Delta\text{row}| = 1$ (rook).
   - Bounding box per axis: $K_a = \max a - \min a + 1$ and $K_b = \max b -
     \min b + 1$. They differ by one for 174 values of $n$ in [200, 5000],
     for example 17 × 18 at $n = 250$. At $n = 2000$: 51 × 51.
2. **Region quotas** (a cartogram). $n_r$ is the largest-remainder
   apportionment of $n p_r$, with $p_r = r^{-0.8} / \sum_s s^{-0.8}$ the
   region probabilities of §4: $\lfloor n p_r \rfloor$, plus one for the
   largest remainders, ties to the smaller $r$.
   - So the expected number of policies per postcode is the same in every
     region, before the size tilt.
   - At $n = 2000$: R01 425 … R20 39. At $n = 200$: R20 4.
   - A test checks, for every valid $n$, that the gap between the last
     remainder chosen and the first one left out exceeds $10^{-9}$, so the
     `pow` in $p_r$ cannot change a quota.
3. **Partition into regions** (recursive bisection with connectivity-checked
   cuts). Call `split(cells, regions)` with the country and the list R01 …
   R20.
   - If the list has one region, all the cells go to it.
   - Otherwise, try the split points $j = 0..L-2$ of the list ($L$ regions),
     most balanced first: sort them by $(|2 Q_j - Q|, j)$ with $Q_j =
     \sum_{k \le j} n_k$ and $Q = Q_{L-1}$. Part 1 gets the regions $0..j$
     and $Q_j$ cells.
   - For each $j$, try 8 orderings of the cells in this order:
     - Base orderings: O1 sorts by $(a, -b)$, O2 by $(a, b)$, O3 by
       $(-b, a)$, O4 by $(-b, -a)$.
     - If the bounding box of the current cells is at least as wide as it is
       tall, use O1, O2, O3, O4; otherwise O3, O4, O1, O2.
     - Then try the same four lists reversed.

     Part 1 is the first $Q_j$ cells of the ordering, part 2 the rest.
   - Take the first (split point, ordering) whose two parts are both
     4-connected (`scipy.ndimage.label` with the default cross structure on
     the bounding-box mask), and recurse on both parts.

   This succeeds for every $n$ in [200, 5000]: a probe checked every $n$,
   with exact quotas and connected regions. It fails for 18 values of $n$ in
   100 … 125 (the largest failing $n$ is 125) and for many smaller $n$ (51
   failures in 20 … 200), hence the lower bound 200, which gives R20 at
   least 4 postcodes. A slow test checks every valid $n$ (about 35 s).
4. **Urban rank.** For region $r$ with $m = n_r$ cells and integer sums
   $A = \sum a$, $B = \sum b$ over its cells:
   - the distance to the centroid, exactly in integers, is $d_c = (m a -
     A)^2 + (m b - B)^2$;
   - the rank $k = 1..m$ orders the cells by $(d_c, \text{country order})$.
     $k = 1$ is the capital, the most urban postcode;
   - the index $j = m - k$ runs from rural to urban ($j = 0$ is the most
     rural).
5. **Sizes and thresholds** (size tilt $\kappa_s = 0.5$ *(prov.)*):

   $$
   s_j = \exp\big(\kappa_s\, \Phi^{-1}((j + \tfrac12)/m)\big),
   \qquad
   S_j = \sum_{i \le j} s_i,
   \qquad
   \pi_{r,j} = s_j / S_{m-1},
   \qquad
   t_{r,j} = \Phi^{-1}(S_j / S_{m-1}),\ j = 0..m-2 .
   $$

   - $S$ is a sequential `cumsum`, and $\Phi^{-1}$ is `scipy.special.ndtri`.
   - Urban postcodes are larger: the ratio of the largest to the smallest
     $\pi$ is 21 in R01 at $n = 2000$.
   - At 200 000 policies and $n = 2000$ a postcode expects between 19 and
     404 policies (median 88).
   - At 160 000 training policies it expects 4.46 training claims on
     average (median 3.9, smallest 0.86, largest 18). About 4.5 % of the
     postcodes (89) expect no training claim (Poisson approximation).
6. **Labels.** `"P%05d"`, numbered $1..n$ region by region (R01 first) and,
   within a region, by urban rank (capital first). The label of the rank-$k$
   postcode of region $r$ has the number $\sum_{s < r} n_s + k$.
   - The category list of `postcode` is all $n$ labels in this order.
   - Labels reveal the region, like a postal prefix, and the urban rank,
     which is correlated with the density that `X` already holds. They
     reveal no coordinates.

**`insbench.postcode_table(n_postcodes)`** (public, D-088). A pure function
that returns a new `pandas.DataFrame` on every call, with one row per label
in label order and a fresh `RangeIndex`. Its columns:

- `postcode`: categorical with all $n$ labels as categories;
- `region`: categorical with the categories R01–R20;
- `x`, `y`: float64;
- `col`, `row`: int64.

`n_postcodes` is validated like the knob (§12.1) but must be in 200 … 5000:
0 raises `ValueError`, and a wrong kind raises `TypeError`.

Coordinates are never columns of `X`. The card does not store them: the
table is rebuilt from `n_postcodes`. A model whose `fit` sees only a
`Dataset` finds $n$ as the length of the category list of `postcode`. The
CLI writes the table (§12.11). It is exported in `insbench.__all__`.

**Sampler** (inside `sample_features`, after `density`, only when $n > 0$).
With $r(i)$ the policy's actual region and $Z_i$ the standard normal of its
density draw ($\log D = m_{\tilde r} + 1.1 Z$, §4, with $\tilde r$ the region
the density uses, actual or ghost):

1. Draw $\varepsilon_i \sim N(0, 1)$, one per policy, with one vectorised
   `standard_normal` draw from `features/postcode`.
2. Set $Z^\text{used}_i = Z_i$ if the policy is coupled (below), otherwise
   the ghost $Z'_i$.
3. Compute $U^*_i = \rho_c Z^\text{used}_i + \bar\rho_c\, \varepsilon_i$, with
   $\rho_c = 0.95$ *(prov.)*. $\bar\rho_c$ = `math.sqrt(1 - rho * rho)` is
   computed once as a Python float, written `rho * rho`, not `rho**2`.
4. Find $j^*_i = \#\{j : t_{r(i), j} \le U^*_i\} \in 0..n_{r(i)} - 1$
   (`searchsorted(..., side="right")`, one call per region). The postcode
   is the one of urban rank $k = n_{r(i)} - j^*_i$ in region $r(i)$.

Properties:

- **Exact shares.** $Z^\text{used} \sim N(0, 1)$, independent of the region,
  so $U^* \sim N(0, 1)$ and $\Pr(\text{postcode } j \mid r) = \pi_{r,j}$
  exactly, at every $d$.
- **Urban means dense.** Within a region, $\operatorname{corr}(Z, U^*) =
  d\rho_c$ ($\rho_c$ at $d = 1$): urban postcodes hold the dense policies.
  At $d = 1$ the sd of the log density within a postcode is about
  $1.1\sqrt{1 - \rho_c^2} \approx 0.34$.
- **Latent $Z$.** The copula uses the latent $Z$, not the observed density.
  So the postcode marginal does not change when density follows a ghost
  region (§4), with the clip at 30 000, or with time. Covariate drift
  (§12.8) shifts $\log D$ without transporting $Z$, so $\Pr(\text{postcode}
  \mid \text{region}, \tau) = \pi$ at every start time. Postcodes do not
  drift; the density of every postcode moves by the same shift.
- **Reproducibility.** $U^*$ uses only IEEE basic operations on the variates.
  A postcode can flip between platforms only if $U^*$ falls within an ulp of
  a threshold ($t$ uses `exp` and `ndtri`), about $10^{-16}$ per policy: the
  same class as the inverse CDFs of brand and fuel.
- **Prefix stability.** Each stream makes one draw of length $n$, and policy
  $i$'s postcode depends only on its own draws.
- **Nesting.** The postcode always lies in the policy's actual region. This
  is a logical constraint, not a coupling.

**DAG reading.** The postcode is a node of the fixed feature DAG (§4) with
the parents `region` and the latent normal $Z$ of `density` (the ghost $Z'$
for an uncoupled policy), plus its own normal $\varepsilon$. Given its
parents it has a fixed conditional distribution, which `feature_dag`
records (§12.11). "Copula" names the construction (a bivariate normal
thresholded per region), not a joint law fitted to data, so the overview's
reason for sampling "without copulas" (a world that is easy to reproduce and
to describe in the card) holds. The owner is asked to confirm this reading
or to amend the overview's sentence (§11).

**Sixth coupling** (postcode ← density position, D-055 pattern; D-095).

- Policy $i$ is coupled iff $u_i < d$, with $u_i \sim U[0, 1)$ from
  `features/couple_postcode`. That stream is drawn for every policy iff
  $0 < d < 1$.
- The ghost $Z'_i \sim N(0, 1)$ from `features/ghost_density` is "the
  density position of an independent policy". It is drawn for every policy
  iff $d < 1$.
- At $d = 1$ neither stream is used. At $d = 0$ every policy uses the ghost
  and no coupling stream is drawn.
- Consequences:
  - the postcode marginal and the joint law of (region, postcode) are the
    same at every $d$;
  - within a region, $\operatorname{Cov}(g(\text{postcode}), h(Z)) = d \cdot
    \operatorname{Cov}_1$;
  - the indicators do not depend on $d$, so a policy coupled at a smaller
    $d$ stays coupled at a larger one.
- $R$ draws its postcodes at $d = 1$ from `ref/postcode` with its own $Z$
  (§12.3).

**Covariance.** Matérn 3/2 *(prov.)* plus a nugget, with variance 1:

$$
C(\delta) = (1 - \nu)\Big(1 + \frac{\sqrt3\, \delta}{\ell}\Big) e^{-\sqrt3\, \delta/\ell} + \nu\, \mathbb 1[\delta = 0],
\qquad \nu = 0.1 \text{ (prov.)},\ \ell = \texttt{spatial\_range}.
$$

- Two distinct postcodes at distance $\ell$ have correlation 0.43, and 0.13
  at $2\ell$.
- Neighbouring postcodes at the preset ($n = 2000$, $\ell = 0.15$) have
  correlation 0.87.
- The nugget is the unstructured postcode part (the iid part of the BYM
  models common in actuarial spatial work). It also carries positive
  definiteness (below).

**Torus.** Each axis has its own side ($e = a, b$):

$$
M_e = \operatorname{fast\_len}\Big(\max\big(2(K_e - 1),\ K_e + P\big)\Big),
\qquad
P = \texttt{math.ceil((8.0 * ell) * math.sqrt(n))},
$$

- `fast_len` is the smallest integer $\ge$ its argument of the form
  $2^i 3^j 5^k$, found by integer search. $P$ is evaluated exactly in this
  order, so the sides are the same on every platform.
- The sides are 108 × 108 at the preset and 375 × 375 at (5000, 0.5).
- Wrapped offsets: $\delta_a(i) = \min(i, M_a - i)$, $i = 0..M_a - 1$, and
  likewise $\delta_b$.
- The table $c[i, j] = C\big(h\sqrt{\delta_a(i)^2 + \delta_b(j)^2}\big)$ has
  exact integer squares, and the nugget only at $i = j = 0$.
- Its eigenvalues are $\Lambda = \operatorname{Re}\,\texttt{rfft2}(c)$
  (`numpy.fft`, unnormalised forward transform). They are the eigenvalues of
  the block-circulant covariance of the torus.

**Guard.** $\min \Lambda < \nu/4$ raises `WorldError`.

- A scan over $n$ = 200, 250, …, 5000 and 49 equally spaced $\ell$ in
  [0.02, 0.5] gave a smallest eigenvalue of 0.076 ($n = 4900$, $\ell = 0.5$).
- The Matérn part alone is indefinite on the torus at long ranges, so
  positive definiteness rests on the nugget.
- A slow test over every valid $n$ and that $\ell$ grid (about 100 s on one
  core) reports the true worst case and asserts that it is at least
  $\nu/4$. A probe over every $n$ at $\ell = 0.5$ found a smallest
  eigenvalue of about 0.075 ($n = 4935$, torus 360 × 360), slightly below
  the 50-step scan.

**Draw.**

1. $W$ = one `standard_normal((M_a, M_b))` from `spatial/field`.
2. $Y = \texttt{irfft2}\big(\sqrt{\Lambda} \odot \texttt{rfft2}(W),\
   s=(M_a, M_b)\big)$.
3. $g_p = Y[a_p - \min a,\ b_p - \min b]$ for every postcode $p$.

Why it is exact:

- $M_e \ge 2(K_e - 1)$, so every offset between two country cells is its
  own wrapped offset, and the torus covariance restricted to the country is
  exactly $[C(\lVert x_p - x_q \rVert)]$.
- With $\Lambda \ge 0$, the map $W \mapsto Y$ is the symmetric square
  root $F^{-1}\operatorname{diag}(\sqrt{\Lambda})F$ of that covariance.
  So $g$ has exactly the target covariance, up to rounding, and
  $\operatorname{Var} g_p = 1$. A probe checked $SS^\top = C$ to
  $2 \times 10^{-15}$ on a small torus.

**Reproducibility.**

- Design probes compared numpy's `rfft2` with `scipy.fft`, the complex
  `fft2`, per-axis transforms in reverse order, and 2-ulp perturbations of
  $c$. The fields differed by at most $10^{-13}$, at the hardest setting.
- The nugget bounds the amplification ($\Lambda \ge \nu/4$). The
  resulting error in $\log\lambda$ is about $10^{-13}$, far inside the
  $10^{-10}$ budget; its effect on the counts is of the class of D-015.
- The field values are stored in the card, and `World.from_dict` never
  redraws them.

**Component `postcode`** (`insbench/components/spatial.py`; built only when
$w_\text{pc} > 0$). On $R$:

1. Region means: $\bar g_r$ is the mean of $g_{p(i)}$ over the policies of
   $R$ in region $r$ (`bincount`).
2. Centred values, for every postcode $p$ (also those absent from $R$):
   $\varrho_p = g_p - \bar g_{r(p)}$, with $r(p)$ the region of $p$ in the
   geometry.
3. Standardisation: $z_\text{pc}(x) = \big(\varrho_{p(x)} -
   \operatorname{mean}_R \varrho\big) / \operatorname{sd}_R \varrho$, over
   the policies of $R$.

Properties:

- On $R$ it has mean 0 and sd 1 and is exactly orthogonal to every function
  of the region. It is a function of the postcode alone: the D-063 analogue,
  since the region is a function of the postcode.
- Its correlation with the density functions of `lin` and `nonlin` is a
  chance property of the world's field, through the copula.
- Guards (§5.1): `WorldError` if $\operatorname{sd}_R\varrho \le 10^{-4}$,
  or if $\varrho$ keeps no more than $10^{-6}$ of the variance of $g$ on
  $R$. The nugget alone keeps about 0.1.
- Card: `world["components"]["postcode"]` = `None`, or a dict with:
  - `target`, `family` (`"matern32"`), `spatial_range`, `nugget`,
    `n_postcodes`, `spacing` ($h$), `torus` ($[M_a, M_b]$),
    `min_eigenvalue`;
  - `field` ($g$, $n$ floats in label order), `region_means` (20 floats),
    `mean` and `sd`.

  `from_dict` recomputes $z_\text{pc}$ from `field` with the same
  operations, bit for bit, and checks the lengths.
- **Truth and region.** λ uses the postcode's value whatever the policy's
  `region` column says. `World.lambda_true` does not check that the postcode
  lies in the policy's region, as licence ≤ age − 18 is not checked (§4);
  task data are always consistent.

**Severity** (D-108). An independent field from `sev_spatial/field`, with
the same family, range, nugget and torus. It is residualised on the region
and standardised over the policies of $R$ in the same way, and weighted by
$\sqrt{w_\text{pc}}$ in $\eta^\text{sev}$. The card block is the same, with
`"target": "severity"`.

**Validation.** When $w_\text{pc} > 0$ the world requires `postcode` and
validates it against the labels of its `n_postcodes`, as for
`vehicle_model`. At weight 0 the column is not read.

**Cost.**

- Sampler at 1 000 000 policies (prototype): about 80 ms and 31 MB
  transient.
- Geometry: under 20 ms per $n$ (cached).
- Field: under 3 ms at the largest torus, and a few MB.
- The card grows by about 50 KB per 1 000 postcodes (two fields).

### 12.6 The truth with vehicle models and postcodes

Decisions: D-084, D-097, D-108.

**Linear predictor.** With $\mathcal C$ = (lin, nonlin, inter, vehicle_model,
postcode), the components in combine order, $w_\text{vm}$ =
`vehicle_model_weight` and $w_\text{pc}$ = `postcode_weight`:

$$
\eta = \sum_{k \in \mathcal C:\, w_k > 0} \sqrt{w_k}\, z_k,
\qquad
\tilde\eta = \eta / \operatorname{sd}_R(\eta),
\qquad
\log\lambda = \beta_0 + s\,\tilde\eta,
$$

- `combine` adds the parts in the order of $\mathcal C$. A part with zero weight is
  not evaluated and creates no stream (D-024). Floating-point addition is
  not associative, so this order keeps η bit-identical when the new parts
  are absent.
- β₀ keeps its closed form (§5.5), so `target_freq` holds exactly on $R$.
  The guards and the clip of §5.5 are unchanged.
- $s$ stays the sd of $\log\lambda$ on $R$ (at the start of the window
  under concept drift, §12.8).
- On $R$:

  $$
  \operatorname{Var}_R(\eta) = \sum_k w_k + 2\sum_{k<l}\sqrt{w_k w_l}\,
  \operatorname{corr}_R(z_k, z_l)
  $$

  as in §5.5:
  - $z_\text{vm}$ is orthogonal on $R$ to every function of the brand, and
    nearly uncorrelated with everything else;
  - $z_\text{pc}$ is orthogonal on $R$ to every function of the region, and
    correlated with density functions only by chance.
- So $\operatorname{Var}_R(\eta) \approx \operatorname{Var}_R(\eta_2) +
  w_\text{vm} + w_\text{pc}$, with $\eta_2$ the base part.
- The sd of each hc effect in $\log\lambda$ on $R$ is exactly
  $s\sqrt{w_k}/\operatorname{sd}_R(\eta)$, because $z_k$ has sd 1 there.
  Both factors are in the card.
- Estimate at the level-3 preset: $\operatorname{Var}_R(\eta) \approx 1.35 +
  0.30 = 1.65$, using the level-2 value of §5.5. That gives about
  $0.6\sqrt{0.15/1.65} \approx 0.18$ per effect (a relativity of 1.20 per
  sd), and about $0.6\sqrt{1.35/1.65} \approx 0.54$ for the base part.
- **Nesting of levels.** For one `dgp_seed`, $z_\text{lin}$,
  $z_\text{nonlin}$ and $z_\text{inter}$ at level 3 equal those of level 2,
  because the base columns of $R$ and their streams are unchanged. The
  level-3 truth is the level-2 η plus the two hc parts, renormalised, with
  β₀ recalibrated. A test checks that the components on $R$ are identical.
- **Which columns λ reads.** λ depends on `vehicle_model` iff $w_\text{vm} >
  0$ and on `postcode` iff $w_\text{pc} > 0$. Neither is in any interaction
  term: adding them to the whitelist would change its permutation and break
  level 2.

**Severity world** (D-108). Severity is built like the frequency, with
independent draws, as D-065 requires:

$$
\eta^\text{sev} = \sum_{k \in \mathcal C:\, w_k > 0} \sqrt{w_k}\, z^\text{sev}_k
$$

with the same weights and order. $z^\text{sev}_\text{vm}$ and
$z^\text{sev}_\text{pc}$ are as in §12.4 and §12.5.

- γ₀ and `mu_true` keep the formulas of §10.3. The directions table of §10.3
  is unchanged; the hc components have no direction.
- The hc draws of frequency and severity are independent, so the hc effects
  add no correlation between $\log\lambda$ and $\log\mu$. At level 3,
  `corr_log_lambda_log_mu` falls below its level-2 value.

**Main effects** (`reference["main_effects"]`, `World.main_effect`) keep the
definition of §5.6: `lin` and `nonlin` of a numeric feature, scaled by
$s/\operatorname{sd}_R(\eta)$. They therefore shrink by
$\operatorname{sd}_R(\eta_2)/\operatorname{sd}_R(\eta)$ against the
level-2 world of the same `dgp_seed`. The hc components depend on model or
postcode alone. So for a numeric feature in no interaction term, two
policies with the same model and postcode still differ by exactly the main
effect, and the directions of §5.3 hold.

**Shares** (D-097). `reference["shares"]` becomes a partition of
$\operatorname{Var}_R(\log\lambda)$ (equivalently of η) with the keys
`linear`, `nonlinear`, `vehicle_model`, `postcode`, `interaction`, in this
order, summing to 1.

Write $R^2(\eta \mid M) = 1 - \operatorname{sd}_R(\operatorname{res}(\eta \mid
M))^2 / \operatorname{sd}_R(\eta)^2$, the least-squares fit on $R$ with an
intercept. $A$ is the additive class design of §5.6 on the ten base features
of $R$ (`additive_class_design`, unchanged), and $z_\text{vm}$, $z_\text{pc}$
are the single standardised component columns, for the components present.
Then:

| Key | Definition | Absent component |
| --- | --- | --- |
| `linear` | $R^2(\eta \mid X_\text{lin})$ (§5.6, dense QR, unchanged) | |
| `nonlinear` | $R^2(\eta \mid A) - $ `linear` | |
| `vehicle_model` | $R^2(\eta \mid A \oplus z_\text{vm}) - R^2(\eta \mid A)$ | 0.0, not computed |
| `postcode` | $R^2(\eta \mid A \oplus z_\text{vm} \oplus z_\text{pc}) - R^2(\eta \mid A \oplus z_\text{vm})$ | 0.0, not computed ($z_\text{vm}$ omitted when absent) |
| `interaction` | $1 - R^2(\eta \mid A \oplus z_\text{vm} \oplus z_\text{pc})$ | |

- **Shortcut.** The shortcut of §5.6 ($R^2(\eta \mid A) := 1$, not
  computed, `interaction` exactly 0) applies only when `inter`,
  `vehicle_model` and `postcode` are all absent.
- **Levels 0–2.** The three old values are computed by the same operations
  as in v0.2, so they are bit-identical, and the two new keys are 0.0.
  Readers and tests that list the keys or assume every share is in $(0, 1)$
  must allow the two zeros.
- **Meaning.**
  - `vehicle_model` is what the model effect adds to every additive function
    of the base features, brand included. It is about
    $w_\text{vm}/\operatorname{Var}_R(\eta)$, because $z_\text{vm}$ is
    orthogonal to the brand and independent of the other features given the
    brand.
  - `postcode` is what the postcode effect adds beyond that. $A$ holds the
    log-density spline, so it can hold the small chance part of
    $z_\text{pc}$ that is tied to density through the copula.
  - `interaction` is what neither additive functions of the base features
    nor the two hc effects hold: the interaction terms, as in §5.6.
- **Computation** (exact least squares, cheap; Frisch–Waugh–Lovell on the
  factor of $A$ that §5.6 already computes and caches per $R$):
  1. $e_0 = \operatorname{res}_A(\eta)$, $q_\text{vm} =
     \operatorname{res}_A(z_\text{vm})$ and $q_\text{pc} =
     \operatorname{res}_A(z_\text{pc})$, each by the triangular solves of
     §5.6, with the residual evaluated from the design;
  2. if `vehicle_model` is present: $e_1 = e_0 - \frac{\langle e_0,
     q_\text{vm}\rangle}{\langle q_\text{vm}, q_\text{vm}\rangle} q_\text{vm}$,
     otherwise $e_1 = e_0$;
  3. if `postcode` is present: $\tilde q_\text{pc} = q_\text{pc} -
     \frac{\langle q_\text{pc}, q_\text{vm}\rangle}{\langle q_\text{vm},
     q_\text{vm}\rangle} q_\text{vm}$ ($= q_\text{pc}$ without
     `vehicle_model`) and $e_2 = e_1 - \frac{\langle e_1, \tilde
     q_\text{pc}\rangle}{\langle \tilde q_\text{pc}, \tilde
     q_\text{pc}\rangle} \tilde q_\text{pc}$, otherwise $e_2 = e_1$;
  4. $R^2_k = 1 - \operatorname{sd}_R(e_k)^2/\operatorname{sd}_R(\eta)^2$.
     Then `nonlinear` $= R^2_0 -$ `linear`, `vehicle_model` $= R^2_1 -
     R^2_0$, `postcode` $= R^2_2 - R^2_1$ and `interaction` $= 1 - R^2_2$.

  $\langle u, v\rangle = \sum_{i \in R} u_i v_i$. A $q$ (or $\tilde q$) that
  keeps no more than $10^{-6}$ of the variance of its $z$ raises
  `WorldError` (§5.1). That cannot happen by construction. The factor of
  $A$ is not changed, so it stays shared by the frequency and the severity.
  The cost is a few sparse products and triangular solves, tens of
  milliseconds at $n_R = 200\,000$.
- **Severity.** The severity reference gets the same five keys from
  $\eta^\text{sev}$, $z^\text{sev}_\text{vm}$ and $z^\text{sev}_\text{pc}$.
- **L3.3** (§12.12) is a criterion on `vehicle_model` + `postcode` of the
  frequency.

**Coefficient recovery** (§8.4, §10.8). `coefficient_recovery` refuses, with
`ValueError`, a task whose `vehicle_model_weight` or `postcode_weight` is
positive, for `target="frequency"` and for `target="severity"`. Both truths
then carry terms outside the 39 columns of the card's coefficients. The
refusals under drift are in §12.8.

`World.linear_coefficients` and `Card.linear_coefficients` keep their
meaning: the `lin` component alone, now scaled by the level-3
$\operatorname{sd}_R(\eta)$. With hc columns at weight 0 the test runs as in
§8.4: the default `PoissonGLM` is then the flat GLM on the sparse engine
(§12.10); its indicator columns have true coefficient 0 and take part in the
Wald test, and the columns that the engine drops (steps 2, 3 and 5 of
§12.10, for example levels without training claims) are unidentified and
left out, with df the number of identified coefficients (open item, §11).
`GammaGLM` ignores the hc columns, so the severity test at weight 0 runs as
in v0.2.

**Ceilings are unchanged** (D-097). `Ceilings`, `Task.ceilings` and the
classes of §8.7 stay as they are:

- both classes are built on the ten base features;
- `vehicle_model` and `postcode` never enter a class, and `Task.ceilings`
  does not pass them;
- at level 3, 1 − additive holds the vehicle-model and postcode effects
  together with the interactions: the share of the attainable Score that no
  additive function of the base features reaches. The level-2 criterion
  1 − additive ≥ 0.08 is not a level-3 criterion.
- The overview's additive class is amended to "any function of each integer
  and categorical **base** feature".

Why: a class with one indicator per postcode, on a 40 000-policy test part,
is dominated by in-sample averaging of the non-additive truth over cells of
about 20 policies. In design probes on tuning worlds 0 and 1, with no
postcode effect at all, the KL-optimal postcode factor on the test part
gained about 0.04 of the Score at 2 500 postcodes, the same with postcodes
drawn at random. That is about the size of the effect such a ceiling would
certify. The level-3 structure is instead certified on $R$, by the exact
shares of L3.3. No public `Ceilings` field changes.

### 12.7 Level 3

Decisions: D-098. The level-3 preset is level 2's knobs plus the
high-cardinality knobs. The tuning rule below kept the provisional values
(D-098); they stay *(prov.)* in the sense of D-091, without a source. The
presets of levels 0–2 are unchanged, with the eight new knobs at
their defaults.

| Knob | Level 2 | Level 3 | Note |
| --- | --- | --- | --- |
| `target_freq`, `signal_strength`, `weights` | 0.10, 0.6, 0.3 / 0.3 / 0.4 | same | the overview's 0.3 / 0.3 / 0.4 holds literally (D-084) |
| `n_interactions`, `interaction_order`, `step_share` | 3, 2, 0.3 | same | |
| `frailty_var`, `n_noise_features` | 0.3, 10 | same | |
| `dependence_strength`, `full_year_share` | 1.0, 0.25 | same | |
| severity knobs (§10.1) | defaults | same | |
| `n_vehicle_models` | 0 | 400 *(prov.)* | about 33 models per brand, 22 expected training claims per model on average |
| `vehicle_model_weight` | 0.0 | 0.15 *(prov.; kept by the tuning, D-098)* | sd of the effect in $\log\lambda$ about 0.18 (§12.6) |
| `n_postcodes` | 0 | 2000 *(prov.; kept by the tuning, D-098)* | 4.5 expected training claims per postcode |
| `spatial_range` | 0.15 | 0.15 *(prov.)* | about 6.7 cells at $n = 2000$ |
| `postcode_weight` | 0.0 | 0.15 *(prov.; kept by the tuning, D-098)* | sd about 0.18 |
| `covariate_drift`, `concept_drift`, `inflation` | 0 | 0 | drift is switched on by overrides (§12.12) and by level 4 (§13.10) |

The name is `geography`. `description` stays "Cardinality and geography:
hundreds of vehicle models and postcodes with spatially correlated risk."
`structure` (in `list_levels()`) becomes "geography: vehicle models nested in
brands and postcodes nested in regions, with effects within the brand and
within the region, the postcode effect spatially correlated; level 2's
interactions, step functions and noise features stay".

Expected shares at the preset, a formula estimate on $R$ (§12.6), not a
measurement:

- `vehicle_model` and `postcode` each about $0.15/1.65 \approx 0.09$, the
  postcode share a little less where $A$ holds a chance part;
- their sum about 0.17–0.18, against the criterion 0.08 (L3.3);
- measured values at the preset: below and D-098.

**Tuning rule** (D-098; `dgp_seed` 0–99 with `seed` 0 only, D-023, D-090).
Fixed before tuning: `n_vehicle_models` 400, `spatial_range` 0.15,
`n_postcodes` 2000, and level 2's other knobs.

1. **Weights from the shares.** Use one common value $w$ =
   `vehicle_model_weight` = `postcode_weight`, starting at 0.15. Build the
   100 worlds and read `reference["shares"]`. The weights pass if both hold:
   - (a) the smallest, over the worlds, of `vehicle_model` + `postcode` is
     at least 0.12 (a margin over the criterion 0.08);
   - (b) the median over the worlds of each of the two shares is at least
     0.05.

   If they fail, raise $w$ in steps of 0.025, up to 0.30. If only (b) fails,
   and only for one share, raise that share's weight alone. The weights are
   never lowered below 0.15.
2. **Confirm L3.2.** On tuning worlds 0–19 (`seed` 0, 200 000 policies,
   `split("random", 0.2)`), fit `PoissonGLMM()` and `PoissonGLM` without the
   hc columns. Their Score gap must be positive in all 20 worlds, with
   smallest gap ≥ 0.01 *(prov.)*. Record the median, smallest and sd of the gap,
   together with the L3.1 gap.

   If the gap fails, raise both weights by 0.025 and repeat steps 1 and 2.
3. **Runtime.** If `PoissonGLMM` takes more than 15 s at 160 000 training
   policies (§12.10) on the tuning worlds, lower `n_postcodes` to 1500, then
   to 1000, and repeat from step 1.
4. **Record.** Record the chosen values, the share table (median and
   [min, max] of the five shares over the 100 worlds) and the gaps in D-098,
   and update this table. If no setting passes, the design is revisited,
   not the thresholds (invariant 9).

Commands:

```bash
python benchmarks/score_table.py run tuning3.jsonl --levels 3 --first 0 --last 99 --seed 0 --ceilings-only   # shares (rows gain the five shares)
python benchmarks/score_table.py run models3.jsonl --levels 3 --first 0 --last 19 --seed 0                   # step 2
```

**Tuning result** (D-098; tuning worlds only). The provisional preset is
kept.

1. At $w$ = 0.15, the shares over the 100 worlds, median [min, max]:

   | Share | Median [min, max] |
   | --- | --- |
   | `linear` | 0.5354 [0.4671, 0.5700] |
   | `nonlinear` | 0.0463 [0.0309, 0.0736] |
   | `vehicle_model` | 0.0905 [0.0844, 0.0991] |
   | `postcode` | 0.0875 [0.0729, 0.0976] |
   | `interaction` | 0.2377 [0.2165, 0.2664] |
   | `vehicle_model` + `postcode` | 0.1778 [0.1640, 0.1967] |

   Both conditions pass: the smallest sum is 0.1640 ≥ 0.12, and the medians
   0.0905 and 0.0875 are ≥ 0.05.
2. On worlds 0–19, the L3.2 gap (`PoissonGLMM()` minus `PoissonGLM` without
   the hc columns) is positive in 20 of 20 worlds: median 0.0803, smallest
   0.0520 ≥ 0.01, sd 0.0131. The L3.1 gap (minus the flat `PoissonGLM`):
   median 0.5406, smallest 0.4453, sd 0.0550. Median Scores: `PoissonGLMM`
   0.6669, flat `PoissonGLM` 0.1323, `PoissonGLM` without hc 0.5866.
   `spatial=True` beats `spatial=False` in 20 of 20 worlds (gap median
   0.0289, smallest 0.0139).
3. In one process with two BLAS threads, `PoissonGLMM` took 15.1 s on
   world 16 (14.9 s on a second run; 26 updates), above the 15 s of the
   rule, and 7.1 to 11.1 s on worlds 0, 5, 11 and 14. Instead of lowering
   `n_postcodes`, the engine's weighted Gram matrices are now assembled
   block by block (§12.10), after which `PoissonGLMM` takes about 3–8 s at
   this size, with results that agree to rounding.

### 12.8 Calendar time, covariate drift, concept drift and inflation

Decisions: D-086 (owner: dates are always generated and kept outside `X`;
with concept drift or inflation the truth is a period average; hard
invariant 4 amended), D-087 (owner: renewals and cancellations are deferred,
every row stays an independent policy period and exposure stays the draw of
§4.5), D-091 (owner: provisional constants), D-102 (calendar and start
dates), D-103 (covariate drift), D-104 (concept drift), D-105 (claim times
and inflation). The knobs `covariate_drift`, `concept_drift` and `inflation`
(valid $[0, 1]$, default 0, validation of §5.7) are in the knob table of
§12.1; their streams in the stream table of §12.2.

Symbols ($\xi$, $\zeta$, $r$, $\iota$, $K$, $T$, $k_i$, $D_i$, $\tau$, $\kappa$,
$a_i$, $b_i$, $\phi$) are those of the notation table at the start of §12.

**Calendar** (D-102). Constants of `insbench/timeline.py`, fixed (not knobs,
not calibration claims):

| Constant | Value | Meaning |
| --- | --- | --- |
| `ORIGIN` | `numpy.datetime64("2021-01-01", "D")` | day 0; price level 1 (below) |
| `N_START_DAYS` $K$ | 1 826 | start days 2021-01-01 … 2025-12-31 |
| `YEAR_DAYS` | 365 | length of a year, as for exposure (D-021) |
| `HORIZON` $T$ | $(K - 1 + 365)/365 = 6.0$ (exact) | every period at risk ends before $\tau = 6$ |

- Start day: one `random(n)` draw $u_i$ from the sample stream
  `timeline/start`, made for every task at every knob value, and
  $k_i = \min(K - 1, \lfloor K u_i \rfloor) \in \{0, \dots, 1825\}$ (the
  minimum never binds: $\lfloor 1826\,(1 - 2^{-53}) \rfloor = 1825$). An
  IEEE product and floor, identical on every platform.
  `start_date`$_i$ = `ORIGIN + k_i` as `timedelta64[D]` (an integer added
  without a unit is deprecated in numpy).
- $D_i$ is the integer day count of §4.5 (unchanged draws; `sample_exposure`
  is split internally into an integer `_exposure_days` and `days / 365`,
  bit-identical to v0.2), $e_i = D_i / 365$.
- The period at risk is $[\tau_i, \tau_i + e_i)$ in years, the days
  $k_i, \dots, k_i + D_i - 1$. The last day of cover, `start_date + D_i − 1`,
  is at the latest 2026-12-30; it is derivable and not stored.
- A year is 365 days throughout; leap days are calendar labels only (a
  365-day policy starting 2024-01-01 ends 2024-12-30).
- Start days are independent of exposure. At $\xi = 0$ they are independent
  of the features, the exposure, the truth, the claims and the random
  split; at $\xi > 0$ the features depend on them (below).

**Covariate drift** (D-103). A portfolio knob: the world, $R$ and $\beta_0$
do not depend on $\xi$ (D-056), and the truth is the same function of $x$.
The drift is a deterministic transport of the existing draws of §4 by the
policy's own $\tau_i$; no stream gains or loses a draw and no new stream is
used. At $\xi = 0$ the v0.2 code path runs, whatever the start days (no
transport with factor 1 is applied). Rates are per year and *(prov.)*,
identical in every world (D-020):

| Feature | Draw of §4 | Drifted definition (evaluated left to right as written) |
| --- | --- | --- |
| `driver_age` $A$ | $B \sim \text{Beta}(2.0, 3.2)$ | $A = \min\big(90,\ 18 + \lfloor 73\, B^{\exp(-0.03\,\xi\tau_i)} \rfloor\big)$: a monotone transport of $B$ that ages the portfolio |
| `vehicle_age` $V$ | $G \sim \text{Gamma}(1.6,\ \text{scale } 4.5)$ | $V = \min\big(30,\ \lfloor G \cdot \exp(0.04\,\xi\tau_i) \rfloor\big)$: a scale transport (fleet ageing) |
| `density` | $Z \sim N(0, 1)$ | $\log \text{density} = m_{\tilde r} + 1.1 Z + 0.04\,\xi\tau_i$, $m_{\tilde r}$ the log median (§4.3) of the region $\tilde r$ that the density uses (actual or ghost), then clipped to $[1, 30\,000]$; `area` follows |
| `fuel` | one uniform, inverse CDF | logits relative to petrol: diesel $0.1 + 0.04\,(V - 7) - 0.30\,\xi\tau_i$, hybrid $-2.0 - 0.30\,(V - 3) + 0.50\,\xi\tau_i\, e^{-V/5}$, $V$ the vehicle age used; one CDF row per policy (`_row_cdf` of the $n \times 3$ weights $e^{\text{logit}}$), the same uniform and comparison rule as §4 |

- **Ghost parents** (D-103, keeping D-055). Every ghost draw of §4 gets
  the same transport with the policy's own $\tau_i$: the ghost ages inside
  `ghost_licence_years`, `ghost_driver_age` and `ghost_vehicle_power` use
  $B'^{\exp(-0.03\xi\tau_i)}$, the ghost vehicle age uses
  $G' \exp(0.04\,\xi\tau_i)$, and the fuel row of an uncoupled policy uses
  $V'$ and $\tau_i$. The ghost region of `density` and the ghost latent
  density $Z'$ of the postcode (`features/ghost_density`, §12.5) are not
  transported (region and $Z$ do not drift).
- **Followers.** `licence_years`, `bonus_malus`, `vehicle_power`,
  `vehicle_brand`, `vehicle_model` (within the brand actually drawn, §12.4)
  and the noise features follow through the DAG. `region`, the exposure and
  the postcode do not drift: the postcode is drawn from the latent $Z$ and
  the region (§12.5), which the transport does not change, so its
  distribution and the joint distribution of region and postcode are
  exactly those of §12.5 at every $\tau$; the log density within every
  postcode shifts by $0.04\,\xi\tau_i$. The odd noise features keep their
  fixed standardisation constants of §4.4 (population values at
  $\tau = 0$), so their marginals move slightly with their base features.
- **Dependence.** Given $\tau_i$, a ghost has the conditional law of the
  actual parent and the child's law given the parent used does not depend
  on $d$, so the marginal of every DAG feature is the same at every $d$, at
  every $\tau$ and unconditionally. For each edge,
  $\operatorname{Cov}(g(\text{child}), h(\text{parent})) = d\,
  \mathbb E_\tau[\operatorname{Cov}_1(g, h \mid \tau)] +
  \operatorname{Cov}_\tau(\mathbb E[g \mid \tau], \mathbb E[h \mid \tau])$:
  the first term scales with $d$, the second (dependence through the shared
  $\tau$) does not depend on $d$.
- **Pairing** across values of $\xi$ (same `seed`): start dates,
  `driver_age`, `licence_years`, `vehicle_age`, `fuel`, `region`,
  `density`, `area`, the postcode and the exposure are functions of the same
  draws. As for $d$ (D-055), `bonus_malus` (Poisson rates depend on
  $L < 3$), `vehicle_power` (binomial with $p(A)$), `vehicle_brand` and
  `vehicle_model` are not paired.
- **Reproducibility.** The drifted integers are floors of `pow` and `exp`
  results and the drifted fuel rows come from `exp`; a tie within one ulp of
  a threshold is implausible, the class of $\lfloor 73 B \rfloor$ (§2).
- **Exact population values** at time $\tau$ (recomputed by the tests):
  $\Pr(A \ge 18 + j) = 1 - I_{(j/73)^{1/\gamma}}(2, 3.2)$ with
  $\gamma = \exp(-0.03\,\xi\tau)$, $j = 1..72$;
  $\Pr(V \ge v) = Q\big(1.6,\ v e^{-0.04\xi\tau}/4.5\big)$ ($Q$ the regularised
  upper incomplete gamma function), $v = 1..30$; fuel shares from these and
  the logits; the density median is $261.7\, e^{0.04\xi\tau}$. At $\xi = 1$:

| $\tau$ (years) | 0 | 2.5 | 5 |
| --- | --- | --- | --- |
| mean driver age | 45.58 | 47.31 | 49.04 |
| mean vehicle age | 6.680 | 7.416 | 8.215 |
| petrol / diesel / hybrid (%) | 45.45 / 49.88 / 4.67 | 57.69 / 31.62 / 10.69 | 64.41 / 17.88 / 17.71 |
| hybrid share among vehicle age ≤ 2 (%) | 11.3 | 31.4 | 57.9 |
| density median | 261.7 | 289.2 | 319.7 |

  $\xi = 1$ is a strong stress; the implied trends of the expected frequency
  and severity by start year depend on the world and are reported in
  calibration.md from the card's `by_start_year` (tuning worlds only).
  `target_freq` and $s$ hold on $R$ (the portfolio at $\tau = 0$), not on a
  drifted portfolio.

**Concept drift: the drift world** (D-104). For $\zeta > 0$ the world also
holds a drift world on the same $R$; at $\zeta = 0$ nothing of it is built
and no `drift_*` stream is used.

- Components `lin`, `nonlin`, `inter` are rebuilt by the builders of
  §5.2–5.4 with the component target `"drift"`, whose stream roots are
  `drift_lin`, `drift_nonlin`, `drift_inter`: the frequency's signs,
  anchors, shapes, saturation, step features, young-driver prior (D-054)
  and residualisation (D-063); only the roots differ (the mechanism of the
  `sev_*` roots, D-075). The level's `weights`, `step_share`,
  `n_interactions` and `interaction_order` apply; a component with zero
  weight creates no drift stream (D-024).
- **Interaction terms are reused** (D-104). The drift `inter` takes the
  base world's selected terms (the whitelist positions, in selection order)
  and draws nothing from `drift_inter/pairs` or `drift_inter/triples`. Term
  $k$ draws from `drift_inter/term_<kk>`, in the order of `inter/term_<kk>`:
  1 uniform (weight $\omega''_k$), 1 standard normal per level of each
  categorical factor in factor order (scores), 1 uniform (sign; overridden
  by the youth prior where it applies, but always drawn). Its additive basis
  $[D_\text{cat}, S]$ is the base world's (same features, same $R$). So the
  features in no interaction term are the same at every $\tau$.
- The high-cardinality components `vehicle_model` and `postcode` (§12.4,
  §12.5) are **shared**: the drift world uses the base world's $z$ values
  with the same weights, and no drift stream exists for them (a vehicle and
  a place do not change their risk over the window).

Definitions on $R$, with $\eta_0$ the base world's predictor of §12.6 and the
combine order lin, nonlin, inter, vehicle_model, postcode:

- $\eta_1 = \sum_{k:\, w_k > 0} \sqrt{w_k}\, z_k^{(1)}$, with
  $z^{(1)}_k$ the drift components for lin, nonlin, inter and the shared ones
  for vehicle_model and postcode; $\tilde\eta_j = \eta_j /
  \operatorname{sd}_R(\eta_j)$, $j = 0, 1$;
- $\rho_{01} = \operatorname{corr}_R(\tilde\eta_0, \tilde\eta_1)$;
- $m = (1 - \zeta)\tilde\eta_0 + \zeta\tilde\eta_1$,
  $\tilde\eta_\text{end} = m / \operatorname{sd}_R(m)$ (guard of §5.1:
  `WorldError` if $\operatorname{sd}_R(m) \le 10^{-4}$, unreachable unless
  $\rho_{01} \approx -1$);
- $c_\text{end} = \operatorname{corr}_R(\tilde\eta_0, \tilde\eta_\text{end})$;
- $\beta_1 = \log \texttt{target\_freq} - \log \big(\sum_R e\,
  \exp(\operatorname{clip}(s\tilde\eta_\text{end}, \pm 300)) / \sum_R e\big)$,
  with the log-sum-exp shift of §5.5.

The drift world is a function of `dgp_seed` and the truth knobs; $\eta_0$,
$\beta_0$ and every reference statistic of the base world are unchanged by
$\zeta$.

**Log-rate in calendar time.** With $c_{0,i} = \operatorname{clip}(s
\tilde\eta_{0,i}, \pm 300)$ (the scaled predictor of §5.5) and $c_{1,i} =
\operatorname{clip}(s\tilde\eta_{\text{end},i}, \pm 300)$, for $\tau \in [0, T]$

$$
\log \lambda(x_i, \tau) = a_i + b_i\, \tau,
\qquad
a_i = \beta_0 + c_{0,i},
\qquad
b_i = \kappa\zeta + \frac{(\beta_1 - \beta_0) + (c_{1,i} - c_{0,i})}{T},
$$

each evaluated in the order written. $a(x)$ and $b(x)$ are functions of the
features alone; §12.12's frozen-time oracle uses them. At $\tau = 0$ this is
the world of §12.6: $a_i$ is the argument of the exponential of §5.5, so
$\exp(a_i)$ floored is v0.2's λ at levels 0–2. At $\tau = T$ it is
$\beta_1 + c_{1,i} + \kappa\zeta T$. `World.lambda_true(X)` stays the
instantaneous rate at $\tau = 0$. $\kappa$ is the level trend per year
(below).

- At $\tau = T$: $\operatorname{sd}_R \log\lambda = s$ and the
  exposure-weighted $R$-mean of λ is $\texttt{target\_freq}\cdot
  e^{\kappa\zeta T}$; the relativities are those of $\tilde\eta_\text{end}$.
- With $f = \tau/T$ (no clip active): $\operatorname{sd}_R \log\lambda(\cdot,
  \tau) = s\sqrt{(1-f)^2 + f^2 + 2f(1-f)c_\text{end}}$, smallest at
  $f = \frac12$, $s\sqrt{(1 + c_\text{end})/2}$;
  $\operatorname{corr}_R(\log\lambda(\cdot, 0), \log\lambda(\cdot, T)) =
  c_\text{end}$. Between the ends the $R$-mean of λ departs from
  $\texttt{target\_freq}\cdot e^{\kappa\zeta\tau}$ by a Jensen term; its value
  at $T/2$ is stored (card, below).
- $\tilde\eta_1$ does not depend on $\zeta$: a larger $\zeta$ moves further
  towards the same drift world.

**The truth is the period average** (D-086). The truth of a policy is the
expected annual frequency given its features, start date and exposure:

$$
\lambda_{\text{true},i} = \frac{1}{e_i}\int_{\tau_i}^{\tau_i + e_i}
\lambda(x_i, \tau)\, d\tau = \exp(a_i + b_i\tau_i)\,
\phi(b_i e_i).
$$

- Numerics: $L_i = (a_i + b_i\tau_i) + \log\phi(b_i e_i)$ and
  $\lambda_{\text{true},i} = \max(\exp L_i,\ \text{smallest normal float})$,
  the floor of §5.5. $\phi(z)$ is `expm1(z) / z` for $z \ne 0$ (relative
  error a few ulps for every $z$, subnormal $z$ included) and exactly 1 at
  $z = 0$; no series is needed. There is no second clip: $L_i$ lies between
  the endpoint log-rates $a_i$ and $\beta_1 + c_{1,i} + \kappa\zeta T$, both
  below $\log 2 + 600 + 6|\kappa|$ ($\beta_0, \beta_1 \le \log 2 + 300$
  since `target_freq` ≤ 2), so $\exp L_i$ is finite (an internal assertion
  requires $|\kappa| \le 1$); $|b_i e_i| \le |b_i| \le |\kappa| + (600 +
  |\beta_1 - \beta_0|)/6$, so `expm1` cannot overflow.
- Checked against adaptive quadrature to a relative $10^{-12}$ for $b \in
  \{0, \pm 10^{-12}, 0.3, -2, \pm 80\}$ (design probe).
- At $\zeta = 0$ no drift code runs and $\lambda_\text{true}$ is
  `World.lambda_true(X)` bit for bit.
- Counts are drawn as in §5.5 from the unchanged `claims` stream with mean
  $e_i \lambda_{\text{true},i}\Theta_i$, $\Theta$ fresh per policy. This is
  exactly a Poisson process with intensity $\Theta_i\lambda(x_i, \tau)$ on
  the period: its count is Poisson with mean $\Theta_i \int \lambda\, d\tau =
  \Theta_i e_i\lambda_{\text{true},i}$. Hence
  $\mathbb E[N_i \mid x_i, k_i, D_i] = e_i\lambda_{\text{true},i}$, and the
  identity of §8.1 holds with no change to `metrics`.

**Properties of the drifting truth.**

- *Directions* (D-051). Where no clip is active, the part of
  $\log\lambda(x, \tau)$ that depends on $x$ is $s\big[(1 - f) + f(1 -
  \zeta)/\operatorname{sd}_R(m)\big]\tilde\eta_0 + s f\zeta /
  \operatorname{sd}_R(m)\,\tilde\eta_1$, a combination with non-negative
  factors. The main effect of a numeric feature at every $\tau$ is
  therefore a conic combination of the main effects of the two worlds, and
  the monotone directions of §5.3 hold exactly at every $\tau$; for a feature
  in no interaction term (the same set in both worlds) this is the direction
  of the truth itself, for every policy. The unimodality of the driver-age
  valley is not guaranteed by construction (a sum of two valleys need not be
  unimodal); a test over the tuning worlds reports it.
- *Level structure.* Both worlds have the level's structure, so at every
  fixed $\tau$ level 0 is log-linear in $X_\text{lin}$ (plus the shared hc
  effects), level 1 additive and level 2 a sum of the same pairs. The period
  average adds $\log\phi(b_i e_i) \approx b_i e_i / 2$, which depends on
  $x$ only through $b_i$.
- *What a time-aware model can learn.* At level 0, $\log\lambda(x, \tau) \in
  \operatorname{span}[X_\text{lin}, \tau X_\text{lin}]$; a GLM with the date
  and date × feature terms is almost correctly specified, the level trend is
  a date main effect. No baseline of §12.10 uses the date, so all of them
  extrapolate the training period flat.
- *Ceilings* (§8.7, unchanged code) take $\lambda_\text{true}$ of the dataset.
  Under concept drift the truth is not a function of $x$, so a ceiling is the
  best time-unaware member of its class on the dataset (in-sample); the
  level-0 linear ceiling is below 1 there. Covariate drift alone keeps the
  truth a function of $x$ and the ceilings' meaning.
- *Severity* has no concept drift in v0.3 (owner); it drifts through the
  covariate mix and inflation only.

**The level trend κ** (D-104, D-107, D-125). $\kappa$ is a module constant
(`timeline.LEVEL_TREND`, not a knob, identical in every world, D-020),
stored in the card. It is the only tuned constant of this section; the
covariate-drift rates stay fixed *(prov.)*. Value: $-0.12$ per year
(D-107, D-125), the value chosen by the tuning rule of the drift protocol; it
stays *(prov.)* in the sense of D-091 (no source): a stress setting for the
drift criterion, not a calibrated trend (at $\zeta = 1$ the frequency level
falls to $e^{-0.12 \cdot 6} \approx 0.49$ of its start over the horizon). The
rule chooses sign and size (§12.12: candidates in a fixed order, negative
first so that the level trend adds to the frequency trend that the drifting
portfolio already has; deterministic screening on `dgp_seed` 0–99 with
`seed` 0, fitted confirmation on 0–19). None of its eight listed candidates
was confirmed: $-0.04$, $+0.04$ and $+0.06$ failed the screen, and $-0.06$,
$-0.08$, $-0.10$, $+0.08$ and $+0.10$ passed it but not the confirmation.
The negative candidates were then continued in steps of 0.02 (D-125), and
$-0.12$ passed both; the record is in §12.12 and D-107. $|\kappa| \le 1$ is
asserted (the candidates are at most 0.20 in absolute value).

Candidate sources (calibration.md, no numbers used yet): national
insurance-association statistics of motor claim frequency by year (frequency
trend), national vehicle-fleet statistics (fleet age, fuel mix by vehicle
age), population statistics of licence holders (driver age), price indices of
vehicle repair and spare parts (claims inflation).

**Claim times and claim dates** (D-105). Given $x_i$ and $\Theta_i$, claims
arrive at intensity $\propto e^{b_i\tau}$ on the period, so given $N_i$ the
claim times are i.i.d. with density $\propto e^{b_i \tau}$ on $[\tau_i,
\tau_i + e_i)$, independent of $\Theta_i$ (a constant factor), of the
amounts' uniforms and of the other policies. With the claims numbered as in
§10.4 (policy order, then $j$; claim $m$ of policy $i$):

- $v_m$: one `random(M)` draw of length $M = \sum_i N_i$ from the sample
  stream `claim_times`, made for every task (also at $\zeta = r = 0$), in
  claim order; prefix-stable like `amounts`.
- $z_i = b_i e_i$ ($z_i = 0$ at $\zeta = 0$);
  $q_m = v_m$ if $|z_i| < 2^{-1022}$ (zero or subnormal, where the product
  $v_m\operatorname{expm1}(z_i)$ loses its precision), otherwise $q_m =
  \operatorname{log1p}\big(v_m \operatorname{expm1}(z_i)\big) / z_i$, the
  inverse CDF of the density
  $\propto e^{z_i q}$ on $[0, 1)$ ($q_m \ge 0$; rounding can give $q_m$
  slightly above 1 only as $v_m \to 1$).
- Day offset $o_m = \min(D_i - 1, \lfloor D_i q_m \rfloor) \in \{0, \dots,
  D_i - 1\}$; `claim_date`$_m$ = `start_date`$_i$ + $o_m$ days. In exact
  arithmetic $o_m = \lfloor 365\, t_m \rfloor - k_i$, the day that contains
  the claim time. At $\zeta = 0$, $o_m = \min(D_i - 1, \lfloor D_i v_m
  \rfloor)$ is an IEEE product and floor (the minimum never binds there).
- Claim time $t_m = (k_i + D_i q_m)/365$ years, used only by inflation; not
  stored.
- A uniform within the period is right only for a constant rate; under
  concept drift the density must follow the rate, which this sampler does
  exactly (a design probe matched the mean of $q$ to its theoretical value
  within 0.1 standard errors for $z \in \{0.7, -1.3, 10^{-10}\}$).

**Inflation** (D-105). Price index $I(t) = e^{\iota t} = (1 + r)^t$,
$\iota = \operatorname{log1p}(r)$, price level 1 at `ORIGIN`: `target_sev`
(§10.1) is in money of 2021-01-01, and $R$, $\gamma_0$ and the severity
reference statistics (§10.3) describe $\tau = 0$ without inflation.

- Amount (only when $r > 0$; at $r = 0$ amounts are bit-identical to v0.2):
  $\texttt{amount}_m = \big((\mu^0_i \cdot Y(u_m)) \cdot g_i\big) \cdot
  \exp(\iota\, t_m)$, the product of §10.4 evaluated first (with $g_i$
  skipped when it is 1), then one multiplication. Validity is checked after
  it (finite, $> 0$).
- True severity, the claim-weighted mean over the period:

$$
\texttt{mu\_true}_i = \big(\mu^0_i (1 + \rho\varphi)\big)\cdot F_i,
\qquad
F_i = \exp(\iota\tau_i)\cdot\frac{\phi\big((b_i + \iota) e_i\big)}{\phi(b_i e_i)},
$$

  with $\varphi$ the frailty variance of §10.3 (not the function $\phi$);
  $F_i$ is applied only when $r > 0$ ($F_i = \exp(\iota\tau_i)\,
  \phi(\iota e_i)$ at $\zeta = 0$). $F_i$ is the mean of $I(t)$ over the
  claim-time density, so $1 \le F_i \le (1 + r)^6 \le 64$.
  $\texttt{pp\_true}_i = \lambda_{\text{true},i}\cdot\texttt{mu\_true}_i$
  (§10.3, both period quantities).
- Proof: $\mathbb E[I(t)] = \int e^{(b+\iota)t} dt / \int e^{bt} dt$ over the
  period $= e^{\iota\tau_i}\phi((b_i+\iota)e_i)/\phi(b_i e_i)$. Given
  $\Theta_i$, $N_i$ is Poisson and the times are i.i.d. and independent of
  $N_i$ and of $Y$; $g_i$ is a function of $\Theta_i$ only. So
  $\mathbb E[\sum_j \texttt{amount}_{ij} \mid x_i, k_i, D_i] =
  \mu^0_i\, \mathbb E[g_i N_i]\, \mathbb E[I(t)] = e_i\lambda_{\text{true},i}
  \cdot \mu^0_i(1 + \rho\varphi) F_i = e_i\lambda_{\text{true},i}\,
  \texttt{mu\_true}_i$, using $\mathbb E[g_i N_i] =
  e_i\lambda_{\text{true},i}\,\mathbb E[\Theta^{1+\rho}]/\mathbb
  E[\Theta^\rho]$ (§10.4). Checked: closed form against quadrature and
  against Monte Carlo (2 000 000 draws, within 0.1 standard errors; design
  probe).
- The published `claim_date` is the day of $t_m$; the amount uses $t_m$
  itself, so it is not an exact function of the published date (inflation on
  the discrete day was rejected: messier closed forms).

**Exactness of the evaluation.** Rows stay independent given their
observables $(x_i, k_i, D_i)$: no renewals, no holder id, no claim-driven
feature (D-087). With $\mathbb E[N_i \mid \cdot] = e_i\lambda_{\text{true},i}$
and $\mathbb E[S_i \mid \cdot] = e_i\lambda_{\text{true},i}\,
\texttt{mu\_true}_i$ ($S_i$ the total amount), the derivations of §8.1 and
§10.7 go through unchanged, because the unit-deviance differences are affine
in the response: Excess remains the expected excess observed deviance for the
frequency, the severity (weights $e\lambda_\text{true}$) and the pure premium,
for every family, tail, $\rho$, $\xi$, $\zeta$ and $r$, under the random and
the out-of-time split, and whether or not a model uses the date. `Oracle`
scores 1 on both splits.

**Coefficient recovery under drift** (§8.4, §10.8; the refusals for the hc
weights are in §12.6). In addition to the refusals of v0.1, v0.2 and §12.6,
`coefficient_recovery` raises `ValueError`, naming the reason:

| Target | Refused when | Reason |
| --- | --- | --- |
| frequency | `concept_drift` > 0 | the period-average truth is not log-linear in $X_\text{lin}$: $b_i\tau_i$ and $\log\phi(b_ie_i)$ depend on the date and on $x$ through $b_i$ |
| severity | `inflation` > 0 | `mu_true` carries the period factor $F_i$, which depends on the date |

Accepted: covariate drift for both targets (the truth function and the
GLM's specification are unchanged; only the design's distribution moves),
and, for the severity, `concept_drift` > 0 at `inflation` 0. There `mu_true`
is unchanged and the law of an amount given its policy and frailty is that
of §10.4 (no price factor), and $\mathbb E[S_i - N_i\mu_i \mid \cdot] =
e_i\lambda_{\text{true},i}(\texttt{mu\_true}_i - \mu_i)$ for any $\mu_i$, so
the estimating equations of `GammaGLM` (sums over the claims of
$(\texttt{amount} - \mu_i)/\mu_i$ times the design row) stay unbiased at the
true coefficients; only the claim weights move. Tests cover each refusal and
each accepted case.

**Order of the steps** is that of §12.3: the drift world is built with the
world (step 2), the transports run inside the feature draw (step 4),
$\lambda_\text{true}$ is `World.lambda_true(X)` at $\zeta = 0$ and the period
average otherwise (step 7), `mu_true` gets $F_i$ iff $r > 0$ (step 9), the
claim times and day offsets follow the counts (step 10), the amounts get
$\exp(\iota t_m)$ iff $r > 0$ (step 11). `Task` stores the start days
($k_i$, int64) and the claim day offsets ($o_m$, int64) and builds the
datasets' dates from them (§12.9); `Task.__reduce__` and `_restore_task`
carry both.

`World` gains `timeline` and two internal methods, `lambda_period(X, start,
exposure)` and `mu_period(X, start, exposure)`:

- `start` (years since `ORIGIN`) and `exposure` (years) are float arrays of
  the length of `X`, finite, with $0 \le \texttt{start}$, $0 < \texttt{exposure}
  \le 1$ and $\texttt{start} + \texttt{exposure} \le T(1 + 10^{-12})$
  (`ValueError` otherwise; for task data the sum is at most 6 exactly,
  reached only by $k = 1825$, $D = 365$); they return $\exp(a + b\,\texttt{start})\,\phi(b\,
  \texttt{exposure})$ floored, and `mu_true` with $F$ at that period;
- `make_task` calls them with $\tau_i = k_i/365$ and $e_i = D_i/365$ (one
  IEEE division each, so the values are exact functions of the integers);
- the frozen-time oracle of §12.12 calls them with the training mean start
  time $\bar\tau$ in place of $\tau_i$;
- `lambda_period` returns `lambda_true(X)` bit for bit at $\zeta = 0$, and
  `mu_period` returns `mu_true(X)` bit for bit at $r = 0$, whatever the
  period and the other knob;
- `World.from_dict(card.world)` reproduces both from a card.

**Card** (schema 3; the whole card is in §12.11). `world["timeline"]`:
`origin` (`"2021-01-01"`), `start_days` (1826), `year_days` (365),
`horizon_years` (6.0), `concept_drift` and `inflation`.

- `concept_drift` is `null` at $\zeta = 0$, otherwise: `components`
  (`lin`, `nonlin`, `inter`, `None` for a zero weight, else the description of
  §5.2–5.4 with `"target": "drift"`; the drift `inter` stores the reused
  whitelist positions), `shared` (the names of the shared hc components),
  `sd_eta` ($\operatorname{sd}_R \eta_1$), `rho` ($\rho_{01}$), `mix_sd`
  ($\operatorname{sd}_R m$), `correlation_start_end` ($c_\text{end}$),
  `beta_end` ($\beta_1$), `kappa` ($\kappa$), `trend_per_year`
  ($\kappa\zeta$), `horizon_years` ($T$), and `reference`:
  `mean_lambda_weighted_end` ($= \texttt{target\_freq}\, e^{\kappa\zeta T}$
  up to rounding), `mean_lambda_weighted_mid` and `sd_log_lambda_mid`
  (instantaneous λ at $T/2$ on $R$), `n_clipped_end` (policies of $R$ with
  $|s\tilde\eta_\text{end}| > 300$).
- `inflation`: `rate` ($r$) and `log_rate` ($\iota$), at every knob value.
- In `feature_dag(knobs)`, `driver_age`, `vehicle_age`, `density` and `fuel`
  gain a `drift` entry: the rule of the table above and its rates, stored at
  every knob value (the knob itself is in `knobs`), with the sentence that
  ghost parents get the same transport. The `start_date` entry and the date
  statistics of `calibration["achieved"]` are in §12.9.

**Defaults, prefix stability, reproducibility.**

- At $\xi = \zeta = r = 0$ every v0.2 column, $\lambda$, `mu_true`, counts,
  amounts and the random split are bit-identical (no transport, no drift
  world, no factor); the additions are the start dates, the claim dates and
  card schema 3. `timeline` and `claim_times` are new roots (D-008, D-093).
- Prefix stability (§2) holds at every knob value: one vectorised draw per
  generator, and transports, $\lambda_\text{true}$, `mu_true`, claim days
  and the inflation factor are per-policy or per-claim functions of the
  policy's own draws, start day and day count.
- Start days and claim days at $\zeta = 0$ are IEEE products and floors;
  drifted integers are floors of transcendental results (class of §2);
  floats use `exp`, `expm1`, `log1p`, within the rtol $10^{-10}$ of
  invariant 1. The timeline golden snapshots (§12.9) pin them.
- Cost at 1 000 000 policies: two uniform draws, the transports and the
  $\phi$ terms, about 0.1 s and 40 MB; building the drift world adds about
  1 s at level 2 and less at levels 0–1 (estimates; `benchmarks/generation.py`
  measures).

**Tests.** $\xi = 0$ bit-identical to v0.2 for any start days; the exact
population values above against large samples (4 standard errors); the
marginals of the DAG features at $\xi = 1$ equal for $d \in \{0, 0.5, 1\}$,
conditionally on the start year; pairing of the listed features across
$\xi$; $\zeta = 0$ builds nothing; the base components identical for every
$\zeta$; the drift `inter` has the base world's terms; at $\tau = 0$ and $T$:
$\operatorname{sd}_R\log\lambda = s$ and the $R$-means $\texttt{target\_freq}$
and $\texttt{target\_freq}\,e^{\kappa\zeta T}$ (relative $10^{-12}$);
$\lambda_\text{true}$ and $F$ against quadrature (relative $10^{-12}$, $b$
near 0, negative, large); directions of the features in no term at 11 times
on the 100 tuning worlds; a report of valley unimodality; level 0 log-linear
at fixed $\tau$ (linear ceiling of the instantaneous rate ≥ $1 - 10^{-6}$);
claim times: Kolmogorov–Smirnov against the truncated exponential, offsets in
$[0, D_i - 1]$; Monte Carlo of $\sum\texttt{amount}/\sum N$ by bins against
the claim-weighted `mu_true` and of the metric (§8.5) under $\zeta$ and $r$
(4 standard errors); `World.from_dict` reproduces the period truth.

### 12.9 Dates in the API and the out-of-time split

Decisions: D-086 (owner), D-106. Dates are always generated and never part
of `X` (D-086): in `X` they would change `X` and every baseline at the
default knobs (`extra_numeric_columns` would add an integer date linearly to
`PoissonGLM`, as a spline to `PoissonGAM`; a `datetime64` column makes the
LightGBM encoder raise `TypeError`), and freMTPL2 has no date feature. A user
model reads `data.start_date`.

**`Dataset.start_date`.** `Dataset(policy_id, X, exposure, claim_count,
claims=None, start_date=None)`; the new field is last, so positional calls of
v0.2 keep working.

- Accepted input: `None`, or a one-dimensional array of a `datetime64` dtype
  of any unit (a numpy array, a pandas `Series` or `Index` of a time-zone-naive
  `datetime64[unit]` dtype; a list or tuple goes through `numpy.asarray`).
  Anything else (strings, integers, objects, a time-zone-aware dtype, the
  generic unit) raises `TypeError`.
- Rules (`ValueError`): one dimension; length $n$; no NaT; every value a
  whole day (units finer than a day: the value is a multiple of one day;
  coarser units `W`, `M`, `Y` convert exactly to their first day); every
  value representable in `datetime64[s]` (the frame unit).
- Stored converted exactly to `datetime64[D]`, as a read-only view (no copy
  when it already has that dtype), like the other arrays (§6, D-038).
- Equality: `__eq__` also requires both `start_date` to be `None` or both
  equal arrays; a dataset with dates differs from the same dataset without.
  `__reduce__` rebuilds from all fields, so pickling and copying carry the
  dates.
- Datasets of a task (`Task.data`, both parts of `Task.split`) always carry
  `start_date` (independent copies); user-built datasets may omit it.
- `start_date` is a reserved column name (§12.3): `X` may not have a column
  of that name (`ValueError`). A user who adds a date to `X` for a model
  uses another name.

**`Dataset.to_frame()`** appends `start_date` after `claim_count` when it is
not `None`, as `datetime64[s]` (pandas holds no `[D]` unit); the existing
columns keep their positions. The policies table of the CLI is this frame
(§12.11).

**Claims with `claim_date`.** `Dataset.claims` has the columns `policy_id`,
`claim_id`, `amount` (§10.5) or these and `claim_date`, in any order; stored
in the order `policy_id`, `claim_id`, `amount`, `claim_date`.

- `claim_date`: a `datetime64` column of any unit with the dtype and value
  rules of `start_date` (`TypeError`, `ValueError`), stored as
  `datetime64[s]`. An empty frame is accepted whatever its dtypes; its
  stored `claim_date` column is an empty `datetime64[s]`.
- When the dataset has `start_date`, every claim must lie in its policy's
  period: with $\Delta_m$ = `claim_date − start_date` of its policy in whole
  days (exact integer arithmetic) and $D_i = \max\big(1, \lfloor 365\, e_i +
  \tfrac12 \rfloor\big)$ (float64 product; for task data
  $e_i = D_i/365$ and the formula returns $D_i$ exactly, checked for every
  $D_i = 1..365$), $0 \le \Delta_m \le D_i - 1$, otherwise `ValueError`
  naming the first claim. Without `start_date` no range check is made; claims
  without `claim_date` are accepted with or without `start_date`. The
  recorded exposure of v0.4 reaches 448 days, for which the formula also
  returns the day count exactly (§13.5).
- Task datasets always carry `claim_date`: `start_date` of the policy plus
  the stored offset $o_m$ (§12.8). Equality compares it (`DataFrame.equals`,
  D-078).

**Task identity check** (`_positions`, D-037). When `on.start_date` is not
`None`, it must equal the task's start dates of those policies, exactly;
otherwise `ValueError` ("the start_date of k of its n policies differs from
the task's …"). A dataset without dates is still accepted. `on.claims`, its
`claim_date` included, is not looked at (as in §10.7). On tasks with defects
(v0.4) the rule compares id, `claim_count` and `start_date`, not exposure
(§13.8).

**`Task.truth(on)`**: the columns of §10.5, unchanged. `lambda_true` is the
expected annual frequency given the features, the start date and the
exposure (the period average of §12.8), `mu_true` the expected amount of a
claim of the policy (claim-weighted over the period), `pp_true` their
product. At $\zeta = r = 0$ they are the v0.2 values.

**`Task.split("out_of_time", test_size)`** (D-106). `SPLIT_KINDS` becomes
`("random", "out_of_time")`; `_FUTURE_SPLIT_KINDS` becomes empty.

- `test_size` is validated as in §3.1; $n_\text{test} = \lfloor
  \texttt{test\_size}\cdot n + \frac12\rfloor$; both parts non-empty.
- Order the policies by start day descending, then `policy_id` ascending
  (`numpy.lexsort((policy_id, -start_day))`); the test part is the first
  $n_\text{test}$, the training part the rest. Ties on the boundary day go
  to the smaller `policy_id`, as in §3.1. Both parts are sorted by
  `policy_id` and carry their claims and start dates (`_part`). With
  duplicates (v0.4) the training part also holds copies: §13.8.
- Every training policy starts on or before every test policy:
  $\max k_\text{train} \le \min k_\text{test}$. Policies are split by start
  date (underwriting cohort); a training period may run into the test
  window, and exposure is never cut. With `test_size` 0.2 the test part is
  about the policies starting in 2025, $\approx 2.5$ years after the
  training mean.
- No stream is used. The split depends only on `seed` (through the start
  days), $n$ and `test_size`, not on `dgp_seed` or any knob; it is
  deterministic, and the test part of a larger `test_size` contains that of
  a smaller one. Like the random split it is not prefix-stable.
- Always available. Without drift ($\xi = \zeta = r = 0$) the start days are
  independent of the features, the exposure, the truth and the claims, so
  the pair (train, test) has the distribution of a random split of the same
  sizes: a placebo, whose Score differs from the random split's only by
  sampling noise. With $\xi > 0$ only the features shift (covariate shift,
  the truth function is the same); with $\zeta > 0$ or $r > 0$ the truth
  moves as well.
- The overview sentence "the split is deterministic through the stream
  `split`" holds for `"random"` only (§11 addition).

**Card: dates** (§12.11 lists the card).

- `feature_dag(knobs)["features"]["start_date"]`, with the keys of the
  other entries: `dtype` `"datetime64[D]"`, `range` `["2021-01-01",
  "2025-12-31"]`, `parents` `[]`, `definition` "ORIGIN + min(K - 1,
  floor(K * u)) days, u ~ U(0, 1)", `parameters` {`origin`:
  `"2021-01-01"`, `start_days`: 1826}, `coupling` `None`, `stream`
  `"timeline/start"` (the full name: its root is `timeline`, not
  `features`). It is not in `columns`, because it is not a column of `X`.
- `calibration["achieved"]` gains, after the keys of §12.11 and in this
  order:
  - `first_start_date` and `last_start_date` of the task (ISO strings
    `"YYYY-MM-DD"`);
  - `by_start_year`: a list of five entries, one per start year 2021 …
    2025, each with `year`, `n_policies`, `total_exposure`, `n_claims`,
    `observed_frequency` ($\sum N/\sum e$), `expected_frequency`
    ($\sum e\lambda_\text{true}/\sum e$), `observed_severity`
    ($\sum\texttt{amount}/\sum N$, `None` without claims) and
    `expected_severity` ($\sum e\lambda_\text{true}\texttt{mu\_true} /
    \sum e\lambda_\text{true}$). A year without policies has
    `n_policies` 0 and `None` ratios. The sums are computed like those of
    the other `achieved` keys.

  They are statistics of the task (the whole portfolio, not a split), like
  the other `achieved` keys. Under drift they show the trends by cohort
  (§12.8); at the defaults they are flat up to noise.

**Files** (§12.11). In CSV, `start_date` and `claim_date` are written as
ISO dates `YYYY-MM-DD` (`to_csv(..., date_format="%Y-%m-%d")`, so the form
does not depend on the pandas version; every value is a midnight). In
Parquet they are the time-zone-naive timestamp columns that pandas and
pyarrow write for `datetime64[s]`; a reader gets a `datetime64` column whose
unit may depend on the versions, which `Dataset` accepts (above). A user who
rebuilds a `Dataset` from the files passes `start_date=frame["start_date"]`
and the claims table as read. From CSV the hc columns come back as strings,
which `PoissonGLM`, `PoissonGAM` and `PoissonGLMM` refuse (§12.10); rebuild
them as categoricals before fitting these baselines:
`pandas.Categorical(frame["postcode"],
categories=postcode_table(n).postcode.cat.categories)`, and for
`vehicle_model` the categories
`card.feature_dag["features"]["vehicle_model"]["categories"]`. Parquet keeps
the categoricals.

**Golden snapshots** (D-077, additions only; every existing file stays
byte-identical except `rng_raw_streams.json`, which gains entries, §12.11).
Dates are stored as int64 day offsets from `ORIGIN`. `dgp_seed` 0, `seed` 0,
5 000 policies, levels 0, 2 and 3:

| File | Knobs | Content |
| --- | --- | --- |
| `timeline_l{0,2,3}_default.json` | the preset | start days; claims `policy_id`, `claim_id` and the claim day offsets; both parts of `split("out_of_time", 0.2)` (policy ids) |
| `timeline_l{0,2,3}_drift.json` | the preset with `covariate_drift` 1, `concept_drift` 1, `inflation` 0.1 | start days; every column of `X`; exposure; claim counts; `lambda_true`, `mu_true`, `pp_true`; the claims table (`amount` as a float, `claim_date` as a day offset); both parts of `split("out_of_time", 0.2)` |

Integer and categorical columns must match exactly, floats with rtol
$10^{-10}$ (§2). The drift files pin the transports, the drift world, the
period truth, the claim-time sampler and the price index; the default files
pin the start-day and claim-day draws that every task now makes. The
`timeline_l*_drift.json` files depend on $\kappa$ and the level-3 files on
the level-3 preset, so they were written after the tunings of D-107 and
D-098. Both exist: the drift files were written at the tuned
$\kappa = -0.12$ (D-107, D-125).

### 12.10 Baselines (v0.3)

Decisions: D-089 (owner: the flat `PoissonGLM`, the new `PoissonGLMM`,
`GammaGLM` unchanged), D-099 (sparse engine; flat GLM and GAM), D-100
(`PoissonGLMM`), D-101 (LightGBM codes), D-108 (the severity truth has hc
components), D-088 (`postcode_table`). Levels 0–2 (no hc column in `X`):
every baseline gives the v0.2 results bit for bit.

| Baseline | `vehicle_model`, `postcode` in `X` | `start_date` | Engine |
| --- | --- | --- | --- |
| `Null` (every target) | not used | not used | — |
| `Oracle` | not used (looks up the truth) | not used | — |
| `PoissonGLM` | flat one-hot, per-parent reference | not used | sparse engine iff an hc column is present, else statsmodels (v0.2) |
| `PoissonGAM` | the same flat blocks | not used | same rule |
| `PoissonGLMM` (new) | random effects: iid (models), proper CAR (postcodes) | not used | sparse engine |
| `LightGBMPoisson`, `LightGBMTweedie` | integer codes, numeric | not used | LightGBM |
| `GammaGLM` | ignored | not used | statsmodels (v0.2) |

**What the baselines do with dates.** Nothing: `start_date` is not a column
of `X`, and no baseline reads `Dataset.start_date` or the claim dates. Under
drift every baseline therefore extrapolates its training period flat, which
is what the drift acceptance (§12.12) measures. A user column added to `X`
under another name is treated by its dtype as in v0.2 (numeric: linear in
`PoissonGLM`, `GammaGLM` and the GLMM's fixed part, a spline in
`PoissonGAM`, numeric in LightGBM; `datetime64`: ignored by the regressions,
`TypeError` in LightGBM). Coordinates are never columns of `X` (§12.5), so
no baseline uses them; `PoissonGLMM` uses the grid adjacency only.

**High-cardinality columns.** `PoissonGLM`, `PoissonGAM` and `PoissonGLMM`
require a column named `vehicle_model` or `postcode`, when present, to be a
pandas `Categorical` whose categories are exactly, in order, the labels of
the catalogue (§12.4) or of `postcode_table(n)` (§12.5) for $n$ = the number
of categories (`TypeError` for another dtype, `ValueError` for another list;
task data always qualify). The parent of a level (brand of a model, region of
a postcode) and the postcode grid come from these tables, never from the
labels' text. A missing value raises `ValueError` at fit and predict, as
for the brand (v0.4: replaced by the parent's effect, rule 3 of §13.9,
D-127). At predict the column must have exactly the categories seen
at fit (`ValueError` otherwise, naming both numbers of categories).

**Sparse Poisson engine** (`insbench/baselines/_sparse.py`, internal; numpy
and scipy only; D-099). It fits

$$
N_i \sim \text{Poisson}\big(e_i \exp(\eta_i)\big),
\qquad
\eta_i = f_i^\top\beta + \sum_{k} b_{k, c_k(i)},
\qquad
\mathcal L(\theta) = \sum_i \big[N_i\eta_i - e_i e^{\eta_i}\big] - \tfrac12\sum_k b_k^\top P_k b_k
$$

with a dense block $F$ ($n \times p_F$, rows $f_i$, first column the intercept), one-hot
blocks $k$ given by codes $c_k(i)$, the set of levels that have a column (a
level without a column has $b = 0$) and an optional penalty $P_k$ (symmetric,
positive definite on the block), $\theta = (\beta, b_1, \dots)$. Columns of
$F$ and of blocks without penalty are *unpenalised*. The design $X = [F \mid
Z_1 \mid \dots]$ is held as a CSR matrix. The Gram matrix of the rank step
(step 5) is assembled like those of §8.7 (`ceilings._gram`: scipy's
single-threaded sparse product, exactly symmetrised), so the rank decisions
do not depend on BLAS. The weighted Gram matrices $G = X^\top W X$, $W =
\operatorname{diag}(w)$, of steps 7 and 9 (and of the GLMM's $H^{-1}$) are
assembled block by block (`_weighted_gram`): $F^\top W F$ by BLAS, exactly
symmetrised; $Z_k^\top W F$ by one sparse-dense product; the diagonal blocks
$Z_k^\top W Z_k$ and the cross blocks $Z_j^\top W Z_k$ by `numpy.bincount`
over the columns of the policies. They equal the sparse product to rounding
(entries within $2\gamma_{n+1}\sqrt{G_{jj}G_{kk}}$, $\gamma_m = m u/(1 -
m u)$, $u = 2^{-53}$). The penalties are added on the block diagonal.

1. *No claims*: `ValueError` (as §8.6).
2. *D-045 in one pass*, on the unpenalised columns: a column that is
   non-negative, non-zero on some training policy and zero on every policy
   with claims is dropped (coefficient 0, covariance NaN), and the policies
   where it is non-zero are left out of the fit. One `RuntimeWarning` gives
   the number of such columns, the first 10 names in design order and the
   number of policies left out (the statsmodels path keeps naming every
   column). Penalised columns are never dropped.
3. Unpenalised columns that are zero on every kept policy are dropped
   silently (coefficient 0, covariance NaN). One pass suffices, and the code
   asserts it: a left-out policy lies in the support of a dropped column, so
   it has no claim, and every kept column that had a claim keeps it.
4. With $n_\text{fit}$ kept policies and $k$ remaining unpenalised columns,
   $n_\text{fit} \le k$ raises `ValueError` with the text of §8.6.
5. *Rank*: `dpstrf` of the exposure-weighted Gram matrix of the remaining
   unpenalised columns on the kept policies, scaled to unit diagonal, with
   `RANK_TOLERANCE` $10^{-10}$ (§8.7). Columns outside the pivoted rank are
   dependent: coefficient 0, covariance NaN in their rows and columns only
   (the statsmodels path returns the minimum-norm solution and a wholly NaN
   covariance; amendment of D-045 in D-099).
6. *Start*: the intercept at $\log(\sum N/\sum e)$ of the kept policies,
   every other coefficient 0, or a given start (warm start of the GLMM).
7. *Newton*, at most `MAX_ITERATIONS` = 100 iterations. With $\mu_i = e_i
   e^{\eta_i}$, $g = X^\top(N - \mu) - P\theta$ and $H = X^\top
   \operatorname{diag}(\mu) X + P$ on the kept columns, solve $H\Delta = g$
   by Cholesky after unit-diagonal scaling; if that factorisation fails,
   solve on the columns kept by `dpstrf` of the scaled $H$ (step 0
   elsewhere). With $\delta\eta = X\Delta$ and the objective change of the
   step size $\alpha$, summed term by term,
   $G(\alpha) = \sum_i [N_i\alpha\,\delta\eta_i - \mu_i
   \operatorname{expm1}(\alpha\,\delta\eta_i)] - \alpha (P\theta)^\top\Delta
   - \tfrac12\alpha^2 \Delta^\top P \Delta$:
   - if $\max_i |\delta\eta_i| < 10^{-10}$: take the full step; converged;
   - else if $|G(1)| < 10^{-12}(|\mathcal L(\theta)| + 1)$: take the full step
     if $G(1) \ge 0$; converged (this stops a fit whose estimate does not
     exist in some direction, where $\delta\eta$ stays of order 1 while the
     gain vanishes);
   - else take the largest $\alpha \in \{1, \frac12, \dots, 2^{-59}\}$ with
     $G(\alpha) \ge 0$; if there is none, stop: not converged.
   Not converged (no step size, or 100 iterations): `converged` is `False`
   and a `RuntimeWarning` says so. Coefficients that are not finite raise
   `RuntimeError`.
8. *Separation check* after every fit: a fitted training rate $\mu_i/e_i$
   below `MIN_RATE_RATIO` $\cdot\sum N/\sum e$ (kept policies) gives the
   `RuntimeWarning` of the statsmodels path, with the same text.
9. *Covariance* (fits without penalty): HC0, $B M B$ with $B = H^{-1}$ on the
   independent kept columns and $M = X^\top\operatorname{diag}((N -
   \mu)^2)X$, assembled the same way; NaN as in steps 2, 3 and 5.

The engine is deterministic: no random numbers, fixed start, order and
tolerances; LAPACK only on dense $p \times p$ matrices (results agree across
platforms to rounding, and baselines are not golden-tested). Target at
160 000 training policies and the level-3 preset (about 2 450 columns):
≤ 5 s and ≤ 1.5 GB for the flat GLM (a prototype took 1.4 s at 1 709
columns on a tuning world).

**Flat `PoissonGLM` and `PoissonGAM`** (D-089, D-099). The engine is used
iff `X` has a column `vehicle_model` or `postcode`, whatever its truth
weight (a model cannot know it); otherwise the v0.2 statsmodels path runs
unchanged.

- Design: the v0.2 design (`PoissonGLM`: the 39 columns of $X_\text{lin}$,
  then the extra numeric columns; `PoissonGAM`: its splines and one-hot
  columns of §8.6), then one unpenalised block per present hc column,
  `vehicle_model` first: one indicator per level except one reference level
  per parent, in category order, named `vehicle_model[<label>]` and
  `postcode[<label>]`. With the brand and region one-hot of the v0.2 design
  the span is the full one-hot of the hc column.
- Reference of a parent (brand, region): among its levels with at least one
  training claim, the one with the most training exposure; the smallest code
  on a tie. D-099 restricts the rule "most training exposure" to levels with
  training claims, because a reference without claims would leave the
  parent's effect without a finite estimate (the reference rate wants 0
  while the other levels have claims). A parent without training claims
  takes, among all its levels, the one with the most training exposure (the
  smallest code on a tie, hence the smallest code when the parent has no
  training policy); the hc columns of its levels are then all dropped (steps
  2 and 3 of the engine). The exposure of a level is the exactly rounded sum
  (`math.fsum`) of its training policies' exposures, so the choice does not
  depend on the row order.
- A level without training claims is dropped by D-045 and so predicted at
  its parent's reference rate; a level without training policies likewise.
  The references are not a public attribute: they are the levels without a
  column in `columns`.
- `params`, `covariance`, `std_errors`, `converged` and `n_iter` keep their
  meaning; on this path `n_iter` counts Newton iterations and the covariance
  follows step 9.
- At the level-3 preset every flat fit warns (postcodes without training
  claims); tests run under `filterwarnings = error` expect the warning.
- `GammaGLM` shares the v0.2 linear design class with `PoissonGLM`; the hc
  blocks are added in `PoissonGLM` only, so `GammaGLM` is unchanged.
- Equivalence tests: on designs that both engines can fit (levels 0–2 and a
  small design with one-hot blocks), coefficients and fitted log rates agree
  within $10^{-8}$ (relative to $\max(1, |\cdot|)$) and the HC0 covariances
  within $10^{-6}$; on a separated toy design both paths warn and flag the
  same policies below `MIN_RATE_RATIO`.

**`PoissonGLMM(*, spatial=True)`** (new public baseline,
`insbench.baselines`; core dependencies only; D-100). `spatial` must be a
`bool` (`TypeError`).

- *Fixed part*: `PoissonGLM`'s v0.2 design ($X_\text{lin}$, brand and region
  one-hot included, then the extra numeric columns), unpenalised, with steps
  2–5 of the engine.
- *Random effects*, one block per hc column present, every level of the
  category list (no reference):
  - `vehicle_model`: $b_m \sim N(0, \lambda_m^{-1} I)$, shrinkage around
    the brand's fixed effect (credibility; Ohlsson and Johansson 2010,
    ch. 4);
  - `postcode`: precision $S_p = \lambda_s L_G + \lambda_n I$, with $L_G =
    D_G - A_G$ the Laplacian of the rook graph of the grid
    (`postcode_table(n)`: an edge iff $|\Delta\text{col}| +
    |\Delta\text{row}| = 1$; the digital disc is 4-connected, so $L_G$ has
    one zero eigenvalue). This is a proper conditional autoregressive prior
    of Leroux type (Leroux, Lei and Breslow 2000), precision $\tau_p[\rho_p L_G
    + (1 - \rho_p) I]$ with $\tau_p = \lambda_s + \lambda_n$, $\rho_p =
    \lambda_s/\tau_p$; it is not "ICAR plus iid" (BYM). With `spatial=False`,
    $S_p = \lambda_n I$.
- *Inner fit* at fixed penalties: the engine on the fixed part and the
  penalised blocks (policies left out by step 2 are left out of every block).
- *Penalties by empirical Bayes*: the Laplace-approximate marginal likelihood
  maximised by the generalised Fellner–Schall update (Wood and Fasiolo 2017,
  Biometrics 73, 1071–1081), with $H$ the penalised Hessian of the converged
  inner fit and $\hat b$ its random effects:

$$
\lambda_j \leftarrow \lambda_j\,
\frac{\operatorname{tr}(S_\lambda^{-1} S_j) - \operatorname{tr}(H^{-1} S_j)}{\hat b^\top S_j \hat b}
$$

  | Penalty | $\operatorname{tr}(S_\lambda^{-1}S_j)$ | $\operatorname{tr}(H^{-1}S_j)$ | $\hat b^\top S_j\hat b$ |
  | --- | --- | --- | --- |
  | $\lambda_m$ | $L_m/\lambda_m$ | $\operatorname{tr} H^{-1}_{mm}$ | $\lVert\hat b_m\rVert^2$ |
  | $\lambda_s$ (spatial) | $\sum_r \omega_r/(\lambda_s\omega_r + \lambda_n)$ | $\sum_p \deg_p (H^{-1})_{pp} - 2\sum_{(u,v)\in E}(H^{-1})_{uv}$ | $\sum_{(u,v)\in E}(\hat b_u - \hat b_v)^2$ |
  | $\lambda_n$ (spatial) | $\sum_r 1/(\lambda_s\omega_r + \lambda_n)$ | $\operatorname{tr} H^{-1}_{pp}$ | $\lVert\hat b_p\rVert^2$ |
  | $\lambda_n$ (`spatial=False`) | $L_p/\lambda_n$ | $\operatorname{tr} H^{-1}_{pp}$ | $\lVert\hat b_p\rVert^2$ |

  $L_m$, $L_p$ are the numbers of levels, $E$ the edges, $\omega_r$ the
  eigenvalues of $L_G$, computed once per `n_postcodes` by `eigvalsh` of the
  dense $L_G$ (cached; negative rounding set to 0): the country is a disc, so
  there is no closed-form spectrum. The needed blocks of $H^{-1}$ come from
  its Cholesky factor (LAPACK `dpotri`), once per outer iteration. All
  penalties are updated together from the same fit. The new value is
  clipped to its bounds; when the numerator is $\le 0$ or the denominator is
  0 (no information on the block, or $\hat b = 0$) it is set to its upper
  bound.
- *Bounds*: $\lambda_m, \lambda_s \in [10^{-2}, 10^8]$; $\lambda_n \in [1,
  10^8]$ when spatial ($\lambda_n$ is the properness weight: without the
  bound EB drives it towards 0 on smooth fields and does not converge; the
  bound caps the variance of the smoothest modes at 1, harmless for effects
  of sd about 0.2), $[10^{-2}, 10^8]$ otherwise. Start: every $\lambda_j =
  1/0.3^2$.
- *Loop*: inner fit (cold start of step 6, then warm-started from the
  previous inner solution), update; stop when $\max_j |\log\lambda_j^\text{new}
  - \log\lambda_j^\text{old}| < 0.01$ (a penalty that stays at its bound
  contributes 0), at most 200 updates, otherwise a `RuntimeWarning`. Then a
  final inner fit at the last penalties gives the estimates. No
  cross-validation and no random numbers.
- *Warnings*, each kind at most once per `fit`. Steps 2–5 run once, before
  the loop, because the fixed part and the left-out policies do not change
  between inner fits, so the D-045 warning of step 2 is issued once. The
  inner fits of the loop issue no warning; one that stops without
  converging is used as it stands and does not set `converged` to `False`.
  The final inner fit issues the warnings of steps 7 and 8, and the loop its
  own warning after 200 updates.
- *Without hc columns* it fits the fixed part alone through the engine (no
  update loop) and agrees with `PoissonGLM` within $10^{-8}$ (test).
- *Prediction*: $\exp(f^\top\hat\beta + \sum_k \hat b_{k, c_k})$ with the
  clip of the v0.1 regressions. A level without training policies has its
  penalised estimate: 0 (its parent's fixed effect) in an iid block; in the
  spatial block the neighbour average $\lambda_s\sum_{q \sim p}\hat b_q /
  (\lambda_s \deg_p + \lambda_n)$, from the stationarity condition.
- *Attributes* (after `fit`, `RuntimeError` before): `columns` and `params`
  (fixed part, as `PoissonGLM`), `random_effects` (dict: `"vehicle_model"`,
  `"postcode"` → `pandas.Series` over all labels in category order),
  `variance_components` (dict of floats: `sigma_vehicle_model` $=
  \lambda_m^{-1/2}$; spatial: `tau_postcode` $= \lambda_s + \lambda_n$ and
  `rho_postcode` $= \lambda_s/(\lambda_s + \lambda_n)$; otherwise
  `sigma_postcode` $= \lambda_n^{-1/2}$), `converged` (outer loop and final
  inner fit converged), `n_outer` (number of updates), `n_iter` (Newton
  iterations over all inner fits). `random_effects` and
  `variance_components` have only the keys of the present blocks, in block
  order (`vehicle_model` first); both are empty dicts without hc columns.
  No covariance. `repr`: `PoissonGLMM(spatial=True)`. Frequency only; no
  severity counterpart in v0.3.
- *Cost target*: ≤ 15 s at 160 000 training policies and the level-3 preset
  (dominated by $H^{-1}$, about $p^3$ per outer iteration; at
  `n_postcodes` 5 000 `eigvalsh` alone takes about 10 s, once per process).
- *Tests*: simulated nested Poisson data: $\hat\sigma$ within 20 % of the
  truth, lower Excess than the flat GLM; an unseen postcode predicted from its
  neighbours; the $\lambda_n$ bound active on a smooth toy, with a Score change
  below $10^{-3}$ between bounds 1 and 0.1; non-convergence warns;
  deterministic; importable without statsmodels and LightGBM.

**LightGBM** (D-101). In `LightGBMPoisson` and `LightGBMTweedie` the schema
hc features `vehicle_model` and `postcode`, and only these, enter as integer
codes, as numeric features: for a `Categorical` column the position in its
category list (brand-major and region-major orders, so contiguous code ranges
are brands and regions), for a string or object column the position in the
sorted distinct training labels (the encoder's v0.2 rule); a missing or
unknown value is NaN. Every other categorical, a user's large one included,
stays a native LightGBM categorical, so levels 0–2 are unchanged. Source:
the LightGBM documentation (Advanced Topics, categorical features: for
high-cardinality categoricals "it often works best to treat the feature as
numeric"); native categoricals with the D-044 parameters overfit badly at
these cardinalities.

**`GammaGLM`, `Null`, `Oracle`.** `GammaGLM` keeps its v0.2 design and
ignores both hc columns (they are not numeric); this deviates from D-072's
"design of `PoissonGLM`" (D-089). The severity truth carries the hc
components at level 3 (D-108), which `GammaGLM` therefore misses; a flat
gamma GLM with about 2 400 one-hot columns on about 9 000 training claims
(§12.12) is expected to score far below `Null` (an estimate from the
level-3 design, not measured). `Null` and `Oracle` are unchanged.

**Coefficient recovery** (§8.4, §10.8): the refusals and the test with hc
columns at weight 0 are in §12.6, the refusals under drift in §12.8.

**Benchmarks.** `benchmarks/score_table.py` and `learning_curves.py` fit
`PoissonGLMM` and record a refused fit (`ValueError`, for example
$n_\text{fit} \le k$ at small $n$) as a NaN Score with its message, and count
the fits that warned; comparisons between models report refused or warned
fits separately.

### 12.11 Card (schema 3), command line and golden snapshots

Decisions: D-092, D-086, D-088, D-077. Schema 4, `policies_clean.<ext>` and
the v0.4 goldens: §13.11.

**Card.** `card.SCHEMA_VERSION` becomes 3. The keys change: eight knobs, new
components, a timeline section, and five shares.

- Cards of schema 1 and 2 are refused with the message that says how to
  regenerate them (D-060, D-078 precedent), and so is a dict or JSON form
  without the version.
- Everything else of §6.1 and §10.6 holds:
  - the JSON is strict, ASCII, indented by 2, and byte-identical for the
    same task on the same platform and numpy version;
  - `World.from_dict(card.world)` evaluates the same truth, bit for bit:
    `lambda_true(X)` and `mu_true(X)` (the instantaneous values at
    $\tau = 0$), and the task's `lambda_true`, `mu_true` and `pp_true` as
    `lambda_period(X, k/365, D/365)`, `mu_period(X, k/365, D/365)` and their
    product, with the task's start days $k$ and day counts $D$ (§12.8); at
    $\zeta = r = 0$ the two coincide;
  - `make_task(card.level, n_policies=card.n_policies,
    dgp_seed=card.dgp_seed, seed=card.seed, overrides=card.knobs)`
    regenerates the task.

Changes, in key order:

- **`knobs`:** the 24 knobs of `KNOB_NAMES`.
- **`feature_dag`** = `portfolio.feature_dag(knobs)` (the argument may be
  `None` for the defaults):
  - `columns` lists the columns of `X` before the noise features, in order:
    `FEATURES`, then `vehicle_model` and `postcode` when present.
  - `features` gains `vehicle_model` and `postcode` when present, and
    `start_date` always (§12.9). The drifted features carry their drift rule
    (§12.8).
  - Both entries have the keys of the other categorical entries, in their
    order: `dtype`, `categories`, `parents`, `definition`, `parameters`,
    `coupling`, `stream`.
  - `vehicle_model` entry:
    - `dtype` `"categorical"`, `categories` (the labels), `parents`
      `["vehicle_brand"]`;
    - `definition` "within the policy's brand b: Pr(rank k | b) = (1/k) /
      H(m_b), k = 1..m_b; label '<brand>-<kkk>'";
    - `parameters`: `n_vehicle_models`, `models_per_brand` (12 integers),
      `zipf_exponent` 1.0, and `allocation` "Webster (Sainte-Lague), at
      least 2 per brand, by the brand shares pi_b";
    - `coupling` `None`, `stream` `"vehicle_model"`.
  - `postcode` entry:
    - `dtype` `"categorical"`, `categories` (the labels), `parents`
      `["region", "density"]`;
    - `definition` "U* = rho Z + sqrt(1 - rho^2) eps compared with the
      region's thresholds t_{r,j} = Phi^-1(S_j / S_{m-1}); Z the latent
      normal of density";
    - `parameters`: `n_postcodes`, `rho` 0.95, `size_tilt` 0.5, and
      `quotas` (20 integers);
    - `coupling` {`parent`: `"density"`, `indicator_stream`:
      `"couple_postcode"`, `ghost_stream`: `"ghost_density"`, `ghost`: "Z' ~
      N(0, 1), the latent density position of an independent policy"};
    - `stream` `"postcode"`.

    Coordinates are not in the card: `postcode_table(n_postcodes)` rebuilds
    them (D-088).
- **`world`:**
  - `components`: `lin`, `nonlin`, `inter`, `vehicle_model`, `postcode`, in
    this order, each `None` or the block of §12.4 or §12.5. The same five
    keys appear in `world["severity"]["components"]`, with `"target":
    "severity"`.
  - `timeline`: the calendar, the concept-drift block (`None` at $\zeta =
    0$) and the inflation, as defined in §12.8.
  - `reference["shares"]` and `world["severity"]["reference"]["shares"]`:
    the five keys of §12.6. `linear_coefficients` is unchanged (§12.6).
- **`calibration`:** `targets` is unchanged in keys. `achieved` gains, after
  the v0.2 keys and in this order:
  - `vehicle_models_with_policies` and `vehicle_models_with_claims` (the
    number of catalogue labels with at least one policy, or one claim, in
    the task; `None` without the column);
  - `postcodes_with_policies` and `postcodes_with_claims` (the same for the
    labels; `None` without the column);
  - then the date statistics of §12.9.

Size at the level-3 preset:

- the hc blocks add about 4 800 floats (draws and fields, frequency and
  severity), and the categories add 2 400 labels;
- the card grows by about 0.2 MB;
- at the caps (2000 models, 5000 postcodes) it grows by about 0.6 MB.

**Command line** (§10.9, extended).

- `insbench generate` writes:
  - `policies.<ext>` = `Dataset.to_frame()`: `policy_id`, the columns of
    `X` (with `vehicle_model` and `postcode` before `aux_*` when present),
    `exposure`, `claim_count`, `start_date`;
  - `claims.<ext>`: `policy_id`, `claim_id`, `amount`, `claim_date`;
  - `truth.<ext>`, unchanged;
  - `card.json`;
  - `postcodes.<ext>` = `postcode_table(n_postcodes)` when `n_postcodes` >
    0, whatever `postcode_weight` is.
- Formats: in CSV, categorical columns are written as their labels and dates
  in the form of §12.9. In Parquet, categoricals are dictionary columns and
  dates follow §12.9.
- The rules of §10.9 cover the postcodes file: it is not overwritten without
  `--overwrite`, nothing is written until every input is checked, and a
  failed run leaves DIR as it was.
- After a run with `n_postcodes` = 0, the warning on stderr also names a
  `postcodes.<ext>` left in DIR, which the new card does not describe. Such
  a file is never deleted.
- `--set` takes the new knobs (`--set n_postcodes=2000
  postcode_weight=0.15`). `--level 3` works.
- `insbench levels` prints the eight new knob lines per level and level 3 as
  available. The summary line is unchanged.

**Golden snapshots** (D-077: additions only). Every existing file stays
byte-identical (`world_l{0,1,2}_d{0,1,2}`, the severity files,
`rng_primitives.json`) except `rng_raw_streams.json`, which gains entries
for the new roots while its existing entries stay byte-identical. The
level-3 files and `timeline_l*_drift.json` were written after the tunings
of D-098 and D-107, since they depend on the level-3 preset and on $\kappa$.
Both exist; the drift files hold the tuned $\kappa = -0.12$ (D-107, D-125).

New or extended files:

| File | Content |
| --- | --- |
| `rng_raw_streams.json` (extended) | the nine new roots (additions only; the `meta` line may change) |
| `world_l3_d{0,1,2}.json` | level-3 preset, 5 000 policies: every column of `X` (`vehicle_model` and `postcode` exact), λ, both parts of `split("random")` |
| `severity_l3_d{0,1,2}.json` | `mu_true`, `pp_true`, and the claims table with `claim_date` as an int64 day offset |
| `geography_n{200,2000,5000}.json` | `postcode_table`: `postcode`, `region`, `col`, `row` exact; `x`, `y` as floats |
| `vehicle_models_n{24,400,2000}.json` | labels and `models_per_brand` (exact) |
| `spatial_field_n{200,2000,5000}_d0.json` | `dgp_seed` 0 (the field $g$ of `spatial/field` depends only on $n$, $\ell$ and `dgp_seed`): torus sides (exact) and $\exp(g)$ in label order at $(n, \ell)$ = (200, 0.02), (2000, 0.15) and (5000, 0.5) |
| timeline files | as in §12.9; dates as int64 day offsets from `ORIGIN` |

- The field is stored as $\exp(g)$ because a relative tolerance with
  absolute tolerance 0 fails near 0.
- Never run `--update-golden` on the whole suite. It rewrites the `meta`
  line of files that must stay byte-identical. Run it only on the new or
  extended files, for example `pytest tests/golden/test_golden_rng.py
  tests/golden/test_golden_geography.py --update-golden`, then check that
  `git diff --stat tests/golden/data` lists only those files. Record the
  additions in the CHANGELOG.

### 12.12 Acceptance protocol for v0.3

Decisions: D-085 (owner), D-090 (owner), D-107, D-125. The level-3 criteria come
from the owner's wording. The drift criterion is the roadmap's, with one drift
setting per target fixed by a tuning rule. The v0.3 criteria still hold in
v0.4, whose own protocol is §13.12.

- **Data:**
  - `make_task(level, n_policies=200_000, dgp_seed=d, seed=d)`;
  - `split("random", test_size=0.2)`, and for the drift criterion also
    `split("out_of_time", test_size=0.2)` (§12.9);
  - Scores on the test part of 40 000 policies.
- **Worlds** (D-090, owner):
  - the v0.3 criteria (level 3, frequency at level 3, drift) are checked on
    fresh, pre-registered worlds, `dgp_seed` 2000–2019 with `seed` =
    `dgp_seed`. During the design, toy probes looked at 1000–1019 (the
    model-effect toy at 1000–1019, the drift toys at 1000–1006, a flat-GLM
    separation probe at 1000–1002; this completes the owner's list), which
    is why fresh worlds are used;
  - the criteria of v0.1 and v0.2 (§9, §10.10) stay on 1000–1019 and must
    still hold;
  - presets and drift settings are tuned on `dgp_seed` 0–99 with `seed` 0
    (D-023, D-058). The single exception is the noise estimate of the drift
    tuning rule (step 3 below): `dgp_seed` 0 with `seed` 1–20, which are
    neither acceptance worlds nor acceptance seeds (D-107; this reading of
    D-090 is to be confirmed by the owner, §11).

**Level 3**, in each world 2000–2019 at the level-3 preset (D-085). Models
are fitted on the training part with their defaults (§12.10) and scored on
the test part:

- **L3.1**: `PoissonGLMM()` (`spatial=True`) has a higher Score than the
  flat `PoissonGLM()` in at least 18 of the 20 worlds. The flat GLM has the
  same fixed design plus the one-hot blocks of `vehicle_model` and
  `postcode` (this is the roadmap criterion as written).
- **L3.2**: `PoissonGLMM()` has a higher Score than `PoissonGLM()` fitted
  and scored on the same parts **without** the columns `vehicle_model` and
  `postcode` (dropped from `X` before `fit` and `predict`; the v0.2
  statsmodels path), in at least 18 of the 20 worlds. The hc structure is
  real and learnable. The fixed parts of the two models are identical, so
  the gap is the gain from the two hc effects alone.
- **L3.3**: in every world, `shares["vehicle_model"] + shares["postcode"]
  ≥ 0.08`. These are the exact shares of $\operatorname{Var}_R(\log\lambda)$
  from the world's reference statistics (§12.6), read from the card, with no
  sample noise.
- **Frequency**: on 1 000 000 policies at level 3 (`dgp_seed` 2000, `seed`
  2000), ΣN/Σe is within ±2 % of `target_freq` (a 4-sigma band, as in §9).

**Unchanged data.**

- Every existing golden file is byte-identical, except the added entries of
  `rng_raw_streams.json` (fast suite, §12.11).
- At levels 0–2, on 200 000 policies (`dgp_seed` = `seed` = 2000), each
  override set below, applied to the preset, leaves the listed outputs
  bit-identical to the task at the preset. It also changes what the last
  column says, so the check is not vacuous.

| Override | Bit-identical | Changes (asserted) |
| --- | --- | --- |
| `n_vehicle_models` 400 | every other column of `X`, exposure, start dates, λ, `mu_true`, counts, claims (amounts, claim dates), random split | `X` gains `vehicle_model` |
| `n_postcodes` 2000 | the same | `X` gains `postcode` |
| `spatial_range` 0.3 | everything (`n_postcodes` is 0) | the card only in its knobs (`knobs` and `world["knobs"]`), and there only in `spatial_range` |
| `n_vehicle_models` 400, `vehicle_model_weight` 0.15 | every other column of `X`, exposure, start dates, random split | `X` gains `vehicle_model`; λ, `mu_true`, counts |
| `n_postcodes` 2000, `postcode_weight` 0.15 | every other column of `X`, exposure, start dates, random split | `X` gains `postcode`; λ, `mu_true`, counts |
| `covariate_drift` 1 | exposure, start dates, `region`, random split | `driver_age`, `vehicle_age`, `fuel`, `density` |
| `concept_drift` 1 | `X`, exposure, start dates, `mu_true`, random split | λ, counts, claim dates |
| `inflation` 0.1 | `X`, exposure, start dates, λ, counts, claim dates, random split | amounts, `mu_true` |

The frequency-invariance check of §10.10 (the six v0.2 knobs) still holds.

**Drift** (D-107). The criterion: with drift switched on, every
baseline scores lower out of time.

- **Models**, by target:
  - frequency: `Null()`, `PoissonGLM`, `PoissonGAM`, `LightGBMPoisson`, and
    `PoissonGLMM()` at level 3;
  - severity: `Null(target="severity")` and `GammaGLM`;
  - pure premium: `Null(target="pure_premium")` and `LightGBMTweedie`
    (power 1.5).
- **Scope:** every level 0–3 at its preset plus the drift setting of the
  model's target, every world 2000–2019. Each model is fitted on the
  training part of each split and scored on its test part.
- **Criterion:** $\text{Score}(\text{out\_of\_time}) <
  \text{Score}(\text{random})$ for every model, level and world, with no
  exception.
- **Check:** `Oracle` scores 1 on both splits.
- **Settings** (one per target, applied as overrides to the level preset;
  values fixed by the tuning rule below and recorded in D-107; the tuned
  values are $\kappa = -0.12$ (D-125), $r_S = 0.10$ and $r_P = 0.15$, in
  `insbench.timeline.LEVEL_TREND` and `benchmarks/drift_table.py`):
  - **F** (frequency models): `covariate_drift` 1, `concept_drift` 1,
    `inflation` 0, with the level trend $\kappa$ of §12.8.
  - **S** (severity models): `covariate_drift` 1, `concept_drift` 0,
    `inflation` $r_S$.
  - **P** (pure-premium models): `covariate_drift` 1 and either
    `concept_drift` 0 with `inflation` $r_P$, or, only if the tuned
    $\kappa > 0$, `concept_drift` 1 with `inflation` $r_P$. The frequency
    trend and the inflation must not cancel: with $\kappa < 0$ they would,
    for the Null model of the pure premium. With the tuned $\kappa < 0$, P
    uses `concept_drift` 0.
- **Tuning rule** (D-107; `dgp_seed` 0–99, `seed` 0 (noise estimate:
  `seed` 1–20 on `dgp_seed` 0), levels 0–3, 200 000 policies, `test_size`
  0.2; fixed before any acceptance run).
  1. *Candidates*, tried in this order:
     - F: $\kappa \in (-0.04, -0.06, -0.08, -0.10, +0.04, +0.06, +0.08,
       +0.10)$ per year. Negative first: a falling frequency adds to the
       trend that covariate drift gives the frequency, instead of cancelling
       it.
     - S: $r_S \in (0.05, 0.10, 0.15, 0.20)$.
     - P: $r_P \in (0.10, 0.15, 0.20, 0.30)$; with $\kappa > 0$, the
       variants with `concept_drift` 1 first.
     - *Continuation of F (D-125, 2026-12-16): a revision made after the
       list above was exhausted*, not part of the pre-registered rule. No
       F candidate of the list was confirmed, so, by step 4 (the drift
       design is revisited, not the criterion), the negative candidates
       continue in steps of 0.02: $\kappa \in (-0.12, -0.14, -0.16, -0.18,
       -0.20)$, each screened and confirmed as below. The continuation and
       its stopping point were fixed before the confirmation of $-0.12$ was
       seen; if none of them is confirmed, the owner is asked. The
       criterion, the screen threshold, the 4-sd rule and the noise
       protocol are unchanged.
  2. *Screen* each candidate on all 100 worlds and 4 levels with two
     deterministic proxies, no model fit beyond `Null`. Each proxy is a
     margin $\Delta S = \text{Score}(\text{random}) - \text{Score}(\text{out\_of\_time})$:
     - (i) $\Delta S$ of the target's `Null`;
     - (ii) $\Delta S$ of the *frozen-time oracle*: the truth of each test policy
       with its start time replaced by the mean start time $\bar\tau$ of the
       training part, with its own features and exposure. For frequency
       that is $\exp(a_i + b_i\bar\tau)\,\phi(b_i e_i)$; for severity, the
       `mu_true` of §12.8 at $\bar\tau$; for the pure premium, their
       product. (§12.8 defines $a$, $b$ and $\phi$.) It is what a perfect
       time-unaware model loses.

     A candidate passes the screen if both proxies are ≥ 0.02 *(prov.)* in
     every world and at every level.
  3. *Confirm* the first candidate that passes the screen.
     - Fit every model of the target on worlds 0–19 (`seed` 0), both
       splits, levels 0–3.
     - Estimate $\operatorname{sd}_{m,L}$, the sd of the paired difference
       $\Delta S$ of model $m$ at level $L$, from `dgp_seed` 0 with `seed`
       1–20. Other sample seeds are needed because worlds that share `seed`
       0 share their portfolio (D-058). With 19 degrees of freedom the true
       sd lies within 0.79–1.37 times the estimate (90 %); with 5 seeds it
       would be 0.65–2.37, too loose for a rule over about 660 comparisons
       per acceptance run (33 per world).
     - The candidate is confirmed if $\Delta S \ge 4\operatorname{sd}_{m,L}$
       *(prov.)* for every model in every one of the 20 worlds.
     - Otherwise, try the next candidate, from step 2.
  4. *Record* in D-107: the chosen $\kappa$, $r_S$ and $r_P$, the proxy
     minima, the per-model sds and the smallest margins per model and level.
     §12.8 and this section take $\kappa$ from there. If no candidate
     passes, the drift design is revisited, not the criterion (invariant 9).

**Tuning result** (D-107, D-125; tuning worlds only). Chosen:
$\kappa = -0.12$, $r_S = 0.10$, $r_P = 0.15$, with `concept_drift` 0 in P
because $\kappa < 0$. $r_S$ and $r_P$ are the first candidates of their
lists that pass the screen, and both are confirmed. None of the eight listed
$\kappa$ candidates was confirmed: $-0.04$, $+0.04$ and $+0.06$ fail the
screen, and $-0.06$, $-0.08$, $-0.10$, $+0.08$ and $+0.10$ pass it but not
the confirmation. $-0.12$, the first candidate of the continuation of
D-125, passes both, with a smallest margin of 4.7 noise sds.

- *Screen* (step 2), in the order tried: the smallest proxy over the 100
  worlds per level, (i) `Null` / (ii) frozen-time oracle.

  | Candidate | Level 0 | Level 1 | Level 2 | Level 3 | Screen |
  | --- | --- | --- | --- | --- | --- |
  | F, $\kappa = -0.04$ | 0.0267 / 0.0205 | 0.0407 / 0.0186 | 0.0314 / 0.0202 | 0.0368 / 0.0211 | fails |
  | F, $\kappa = -0.06$ | 0.0718 / 0.0376 | 0.0775 / 0.0351 | 0.0596 / 0.0355 | 0.0708 / 0.0388 | passes |
  | F, $\kappa = -0.08$ | 0.1368 / 0.0659 | 0.1153 / 0.0595 | 0.1246 / 0.0593 | 0.1369 / 0.0661 | passes |
  | F, $\kappa = -0.10$ | 0.1893 / 0.1064 | 0.1906 / 0.0935 | 0.1925 / 0.0924 | 0.2130 / 0.1039 | passes |
  | F, $\kappa = +0.04$ | −0.0005 / 0.0173 | 0.0001 / 0.0167 | −0.0000 / 0.0282 | 0.0007 / 0.0267 | fails |
  | F, $\kappa = +0.06$ | 0.0041 / 0.0354 | 0.0058 / 0.0320 | 0.0068 / 0.0473 | 0.0112 / 0.0450 | fails |
  | F, $\kappa = +0.08$ | 0.0204 / 0.0598 | 0.0230 / 0.0534 | 0.0276 / 0.0715 | 0.0346 / 0.0704 | passes |
  | F, $\kappa = +0.10$ | 0.0492 / 0.0890 | 0.0530 / 0.0808 | 0.0523 / 0.0992 | 0.0663 / 0.1027 | passes |
  | F, $\kappa = -0.12$ (D-125) | 0.3075 / 0.1601 | 0.2712 / 0.1377 | 0.2787 / 0.1355 | 0.2997 / 0.1532 | passes |
  | S, $r_S = 0.05$ | 0.0228 / 0.0878 | 0.0049 / 0.0543 | 0.0118 / 0.0654 | 0.0272 / 0.0741 | fails |
  | S, $r_S = 0.10$ | 0.2503 / 0.3645 | 0.1209 / 0.2208 | 0.1652 / 0.2717 | 0.2373 / 0.3099 | passes |
  | P, $r_P = 0.10$ | 0.0078 / 0.0409 | 0.0046 / 0.0307 | 0.0106 / 0.0347 | 0.0101 / 0.0413 | fails |
  | P, $r_P = 0.15$ | 0.0446 / 0.0887 | 0.0297 / 0.0661 | 0.0515 / 0.0752 | 0.0517 / 0.0895 | passes |

- *Confirmation* (step 3) of every candidate that passes the screen, in the
  order tried: fits on worlds 0–19 with `seed` 0, both splits, the models of
  `benchmarks/drift_table.py`; $\operatorname{sd}_{m,L}$ from `dgp_seed` 0
  with `seed` 1–20. Per level: the smallest ratio
  $\Delta S / \operatorname{sd}_{m,L}$ over the models and worlds (model,
  world), then the number of (model, world) pairs below 4 sd.

  | Candidate | Level 0 | Level 1 | Level 2 | Level 3 | Result |
  | --- | --- | --- | --- | --- | --- |
  | F, $\kappa = -0.06$ | 1.6 (`PoissonGLM`, 18); 40 | 2.4 (`LightGBMPoisson`, 9); 11 | 3.3 (`LightGBMPoisson`, 7); 4 | 1.6 (`PoissonGAM`, 5); 8 | not confirmed |
  | F, $\kappa = -0.08$ | 3.0 (`PoissonGAM`, 5); 15 | 5.6 (`PoissonGAM`, 1); 0 | 3.8 (`LightGBMPoisson`, 5); 2 | 3.4 (`PoissonGLMM`, 5); 3 | not confirmed |
  | F, $\kappa = -0.10$ | 3.2 (`PoissonGLM`, 9); 4 | 4.9 (`LightGBMPoisson`, 16); 0 | 6.4 (`LightGBMPoisson`, 16); 0 | 4.1 (`PoissonGLM`, 5); 0 | not confirmed |
  | F, $\kappa = +0.08$ | 3.4 (`Null`, 14); 1 | 3.5 (`PoissonGLM`, 8); 2 | 4.3 (`PoissonGLM`, 5); 0 | 1.0 (`PoissonGLM`, 2); 22 | not confirmed |
  | F, $\kappa = +0.10$ | 6.0 (`PoissonGLM`, 14); 0 | 3.8 (`PoissonGLM`, 8); 1 | 6.5 (`PoissonGAM`, 5); 0 | 1.9 (`PoissonGAM`, 5); 7 | not confirmed |
  | F, $\kappa = -0.12$ (D-125) | 4.7 (`PoissonGLM`, 5); 0 | 5.7 (`PoissonGAM`, 14); 0 | 5.2 (`LightGBMPoisson`, 5); 0 | 4.7 (`PoissonGAM`, 2); 0 | confirmed |
  | S, $r_S = 0.10$ | 7.8 (`Null`, 0); 0 | 5.0 (`Null`, 3); 0 | 6.0 (`GammaGLM`, 16); 0 | 6.9 (`Null`, 7); 0 | confirmed |
  | P, $r_P = 0.15$ | 7.1 (`Null`, 9); 0 | 4.2 (`Null`, 3); 0 | 6.3 (`Null`, 8); 0 | 5.5 (`Null`, 5); 0 | confirmed |

- *Noise estimate and smallest margins of the chosen settings* (the record
  of step 4): per model and level, the smallest $\Delta S$ over the worlds
  0–19 (world), $\operatorname{sd}_{m,L}$ and their ratio.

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

  Every model of each chosen setting scores lower out of time in every
  world and at every level, and `Oracle` scores 1 on both splits in every
  row. The only warnings in the runs of the chosen settings are the D-045
  warnings of the flat `PoissonGLM` and `PoissonGAM` at level 3 (expected);
  no `PoissonGLMM` fit warns at $\kappa = -0.12$. In the first confirmation
  run ($\kappa = -0.06$) one `PoissonGLMM` fit (world 11, level 3, out of
  time) stopped at the former limit of 50 updates and converges at update
  57, hence the limit of 200 (§12.10, D-118).

**Reported results (not criteria).**

- `benchmarks/score_table.py` at levels 0–3, worlds 2000–2019:
  - the Scores of every baseline;
  - at level 3, also `PoissonGLM` without the hc columns (row name
    `PoissonGLM-nohc`) and `PoissonGLMM(spatial=False)` (row name
    `PoissonGLMM-iid`);
  - the five shares.
- Learning curves at level 3 (`benchmarks/learning_curves.py run
  curves_v03.jsonl --levels 3 --first 2000 --last 2019`; `n_policies`
  10 000, 25 000, 50 000, 100 000 and 200 000; split 0.2):
  - median Scores of the flat `PoissonGLM`, `PoissonGLMM`,
    `PoissonGLM-nohc`, `PoissonGAM` and `LightGBMPoisson`, and of
    `PoissonGLMM(spatial=False)` against `spatial=True`;
  - per $n$, the number of worlds in which `PoissonGLMM` beats each GLM;
  - the ceilings of each test part;
  - a refused fit is recorded as NaN with its message, and fits with a
    D-045 warning are counted separately.
- From `benchmarks/drift_table.py`: per level, model and world, both
  Scores, the margin, the Gini ratio and the overall calibration ratio,
  out of time against random.
- Score depends on $n$, so the Scores are comparable within a level and
  size only (§9).
- L3.1 is expected to hold by a wide margin (below). It certifies that the
  hierarchy is learnable and that the baselines work, not effect sizes. L3.2
  is the informative comparison.

**Implementation.**

- **`tests/test_acceptance.py`** (marked slow). The level-3 table generates
  each world once and fits:
  - the flat `PoissonGLM` (its D-045 `RuntimeWarning` about zero-claim
    postcodes is expected and recorded, as `filterwarnings = error` is in
    force);
  - `PoissonGLMM()`;
  - `PoissonGLM` without the hc columns;
  - and it scores `Null` and `Oracle`.

  On failure the module prints the per-world table: both shares, the three
  Scores, both gaps and the warnings. The frequency and unchanged-data checks
  run as in §9 and §10.10.
- **`tests/test_acceptance_drift.py`** (new) holds the drift criterion. It
  reads the settings and the model lists from `benchmarks/drift_table.py`,
  so the tuned values have one source. It does what the level-3 table does
  per (level, world, setting), with every model on both splits, and prints
  its table on failure.
- **Markers and options** (`tests/conftest.py`). Every v0.3 acceptance test
  (level 3, frequency, unchanged data, drift) is marked `slow` and
  `v03_acceptance`, and the drift criterion also `drift`. A test marked
  `v03_acceptance` is skipped unless `--runv03` is given, and one marked
  `drift` unless `--rundrift` is given, in addition to `--runslow`. So a
  routine `pytest --runslow` never scores the worlds 2000–2019:
  `pytest --runslow --runv03` runs the level-3, frequency and unchanged-data
  checks, and `pytest --runslow --runv03 --rundrift -m drift` the drift
  criterion.
- **Nightly CI** (`.github/workflows/nightly.yml`): the job `slow` runs
  `pytest --runslow` (timeout 60 min); the new job `drift` runs
  `pytest --runslow --rundrift -m drift` (timeout 240 min). Both pass
  `--runv03`, since the level-3 preset (D-098) and the drift settings
  (D-107, D-125) are recorded in `docs/decisions.md`.
- **`benchmarks/drift_table.py`** (new): `run` and `summary`, with
  `--levels`, `--first`/`--last`, `--seed`, `--workers` and `--setting F|S|P`
  (or explicit overrides). It writes JSON-lines rows that can be resumed,
  like `score_table`. `--proxies-only` computes the screening proxies of the
  tuning rule without fitting models.
- **`benchmarks/score_table.py`** gains level 3, `PoissonGLMM`,
  `PoissonGLM-nohc`, the five shares per row and the level-3 criteria lines.
  `benchmarks/generation.py` gains level 3 (target: < 10 s and < 2 GB
  at 1 000 000 policies).

**Feasibility estimates.** These come from the designs' formulas, with
$n_\text{test}/n_\text{train} = 1/4$, about 8 912 expected training
claims, and the summed test Excess($c^*$) of about 1 000 (§9). They are not
from acceptance worlds; the tuning rules measure the real values.

- **Costs per level** (summed test Excess) for a level with $m$ expected
  training claims and an effect of sd $\sigma_\text{hc}$ in $\log\lambda$:
  - flat one-hot estimate: about $\frac14(1 + \frac{5}{6m})$;
  - shrinkage with a known variance: about $\frac14\, m\sigma_\text{hc}^2/(1 +
    m\sigma_\text{hc}^2)$;
  - ignoring the level: about $\frac14\, m\sigma_\text{hc}^2$.

  At the preset, $\sigma_\text{hc} \approx 0.18$ for both effects (§12.6). Summed over
  the catalogue and the postcode sizes of §12.4 and §12.5, in Score units:

| | Flat | Shrinkage (iid) | Ignore |
| --- | --- | --- | --- |
| 400 vehicle models | 0.11 | 0.03 | 0.07 |
| 2000 postcodes | 0.62 | 0.06 | 0.07 |

- **L3.1:** the flat GLM costs about 0.7 of the Score more than the GLMM on
  the hc parts, against a between-draw Score sd of about 0.01 (§9). It holds
  in every world with a very wide margin.
- **L3.2:** the gain of shrinkage over ignoring is about 0.04 (models) plus
  0.01 (postcodes, iid bound; spatial smoothing adds to it), about 0.05.
  A design probe on tuning worlds 0–19, with the non-hc part fitted rather
  than known, found the postcode smoothing gain about 25 % below the
  design's known-offset value, so 0.035–0.05 is expected. The fixed parts
  of the two models are identical, so the gap varies only through the hc
  fits. The tuning rule (§12.7) measured its sd on worlds 0–19 before
  acceptance: 0.0131, with a smallest gap of 0.0520 (D-098).
- **L3.3:** the expected sum is about $0.30/1.65 \approx 0.18$ (§12.7), more
  than twice 0.08. The tuning rule requires a smallest value of 0.12.
- **Frequency:** the relative sd of ΣN/Σe at 1 000 000 policies is about
  0.5 %, as in §9. The hc effects add no sample noise to it, because β₀ is
  exact on $R$.
- **Drift:** a time-unaware model extrapolates the level of the training
  period. The out-of-time test part starts on average $\Delta \approx 2.5$
  years after the training part (the last 20 % of the start days against
  the first 80 %).
  - A log trend $\beta$ per year then costs about $(\beta\Delta)^2/s^2$ of
    the Score out of time, against about $\beta^2 \operatorname{Var}(\tau)/s^2
    \approx 2.1\,\beta^2/s^2$ on the random split.
  - Frequency at $\kappa = -0.06$, the provisional value when this estimate
    was made (plus the trend from the covariate drift): $(0.15/0.6)^2
    \approx 0.06$ out of time against about 0.02 at random. The tuned
    $\kappa = -0.12$ (D-125) doubles the level trend; the measured margins
    are in the tuning result above.
  - Severity at $r_S = 0.10$ ($\iota = 0.095$, $s_\text{sev} = 0.3$): about
    0.6 against 0.2.
  - The pure premium needs a net trend of about 0.1 per year in absolute
    value; hence the separate setting P.

**Runtime** (estimates from the fit times of §9, §10.10 and §12.10, single
process, two BLAS threads; the measurements on tuning worlds follow them).

- **Level 3**, per world: generation about 2 s, flat GLM 2–3 s,
  `PoissonGLMM` up to 15 s, GLM without hc about 1 s. That is about 20 s
  per world and about 7 min for 20 worlds. The 1 000 000-policy frequency
  check adds about 10 s; the unchanged-data checks about 20 s.
- **Drift**, per (level, world): three tasks, two splits.
  - Levels 0–2: about 25 s, with `PoissonGAM` (about 5 s per fit) as the
    largest part.
  - Level 3: about 60 s, with `PoissonGLMM` on both splits.
  - Total: about 45 min for 20 worlds and 4 levels.
  - Peak memory is set by `PoissonGAM`'s dense statsmodels fit at levels
    0–2, about 4 GB at 160 000 training policies (§11).
- **Measured** on a laptop, on tuning worlds with `seed` = `dgp_seed`
  (level 3 on `dgp_seed` 0–2, the frequency and unchanged-data checks on
  `dgp_seed` 5, drift on `dgp_seed` 0 and 1; never on acceptance worlds):
  - level 3: about 5 s per world on an idle machine and up to 30 s under
    load, so 2–10 min for 20 worlds; the frequency check 1.7 s; the
    unchanged-data checks 3–9 s per level;
  - drift: per world about 14, 14, 24 and 28 s at levels 0–3 on an idle
    machine, so 27 min to about 1 h for 20 worlds and 4 levels; peak
    resident set size 4.9 GB at level 2 (`PoissonGAM`).
- **Whole suite:** a routine `pytest --runslow` skips every v0.3 acceptance
  test. `pytest --runslow --runv03` adds the level-3, frequency and
  unchanged-data checks; the drift criterion needs `--rundrift` as well and
  runs in the nightly job `drift` (`-m drift`, timeout 240 min), not in the
  job `slow` (timeout 60 min). `benchmarks/drift_table.py` with
  `--workers` runs the same criterion in parallel for the stage report.
- **Tuning:** the share step of §12.7 costs about 2–3 s per world. The drift
  screen costs about 3 tasks × 4 levels × 100 worlds per candidate (about
  40 min); the confirmation runs one acceptance-sized run on 20 worlds, and
  the noise estimate a second one on `seed` 1–20 of `dgp_seed` 0 (about
  45 min each per confirmed candidate).

**Results:** to be filled in after the acceptance run.

## 13. Real life (v0.4)

This section is the specification of v0.4. It extends §1–§12 and overrides
them where they disagree; §13.12 is its acceptance protocol, and its open
items are the entries marked v0.4 in §11. v0.4 adds **data defects** to the
data that models see, while the truth, the claims and the evaluation stay
clean: missing values, input errors, duplicate records and exposure
artefacts, plus level 4. Defects are an *observation layer*: `make_task`
builds the clean task exactly as in v0.3 and then, only when a defect knob
is positive, derives the observed records from the clean features, the
clean day counts and the start days with sub-streams of the sample root
`corruption` (§13.3). Owner decisions of 2026-12-16:

- the data model and the public API of tasks with defects (D-126):
  `Task.data` and both split parts are the observed data; the split is
  decided on policies with the v0.3 draws, the training part holds every
  record of its policies and the test part only the original record of each
  of its policies; `evaluate`, `evaluate_severity`, `evaluate_pure_premium`,
  `truth` and `ceilings` use the clean exposure, the clean counts and the
  clean truth by policy; on tasks with defects the identity check (D-037)
  compares id, `claim_count` and `start_date`, not exposure; a new public
  `Task.clean_data(on)`, and the command line writes `policies_clean.<ext>`
  when a defect knob is positive; `Card.corruption` and card schema 4;
  eligible integer columns become float64 with NaN iff `missing_rate` > 0;
  no `Task.defects` (§13.6, §13.8, §13.11);
- the baselines handle defects internally, by rules that act only when a
  defect is present (D-127, §13.9);
- renewals and cancellations are deferred again (D-128, amending D-087 in
  timing only); their designs are recorded in §11;
- the v0.4 acceptance criteria and the fresh worlds `dgp_seed` 3000–3019
  (D-129, §13.12);
- duplicates are zero-claim copies with offset ids (D-130, §13.7);
- the knob `exposure_error_rate`, with a recorded exposure that may exceed 1
  (D-131, §13.5);
- the freMTPL2 aggregates listed in D-132 are calibration sources (computed
  locally from OpenML 41214, which lists CC0; the CASdatasets original is
  GPL ≥ 2; only derived aggregates are cited and the data are never
  committed; `calibration.md` states the OpenML id and the exact filter of
  each); every other new constant is *(prov.)* (D-091 extended to v0.4).

The other decisions of the stage are D-133 to D-143.

**Not in v0.4** (D-126, D-128, D-136, D-137, D-138): cancellations and
renewals (§11 holds their recorded designs); claim-level defects (amount
typos, duplicated claim rows, counts that disagree with the claims table);
malformed labels (a label outside the category list or a changed dtype);
gross keying typos that leave the logical range; exposure artefacts that
shrink the exposure; missingness that depends on λ (MNAR on λ); an observed
or missing-data ceiling (§13.8); `Task.defects`. The v0.3 open items on
severity concept drift and a penalised gamma model stay open (§11).

**Defaults** (D-008). The four *defect knobs* are the rates `missing_rate`,
`error_rate`, `duplicate_rate` and `exposure_error_rate`; `missing_mechanism`
is not one. A *defect task* is a task with at least one defect knob
positive; exactly the defect tasks hold an `Observed` (§13.3), and every
other task follows the v0.3 code paths, bit for bit. With every defect knob
at 0, whatever `missing_mechanism` is, `corruption.observe` returns `None`,
no `corruption/*` stream is created (D-024), and every v0.3 output is
unchanged bit for bit: `X` (values and dtypes), exposure, start dates,
`lambda_true`, `mu_true`, `pp_true`, the counts, the claims table, both
splits, the truth table, the ceilings, every baseline result (D-127), the
files of `insbench generate`, and every golden file, `rng_raw_streams.json`
included (no new root). What changes at the defaults is the layout only: the
card (schema 4: five knob keys, `corruption` `None`,
`calibration["achieved"]["observed"]` `None`, §13.11), the five columns of
`list_levels()`, and level 4, which becomes available (§13.10).

Where §13 overrides earlier sections:

| Earlier text | Overridden by |
| --- | --- |
| §1 ($e_i \in (0, 1]$); §4.5; the overview's property row "exposure ∈ (0, 1]" | the clean exposure stays in $(0, 1]$; the recorded exposure of the observed data lies in $(0, 448/365]$ (§13.5, D-131) |
| §2, §12.2, stream maps | §13.2 (sub-streams of `corruption`) |
| §3, §12.3, pipeline | §13.3 (step 13, the observation layer) |
| §3.1, §12.9, splits | §13.8 (decided on policies; copies only in training parts) |
| §4, logical constraints (licence ≤ age − 18, `area` from `density`) | §13.4 (they hold in the clean data; input errors can break them in the observed data) |
| §5.7, §10.1, §12.1, knobs; `FUTURE_KNOBS` of §12.1 | §13.1 (five knobs; `FUTURE_KNOBS` empty) |
| §6, §10.5, §12.9, the datasets of a task | §13.7, §13.8 (observed records, copies, `clean_data`) |
| §6.1, §10.6, §12.11, card (schema 3) | §13.11 (schema 4) |
| §7, §12.1, §12.7, levels (level 4 unavailable) | §13.10 |
| §8, §10.7, §12.9, identity check and evaluation inputs | §13.8 (clean exposure and counts; the identity rule of D-126) |
| §8.4, §10.8, coefficient recovery | §13.9 (refuses a task with any defect knob > 0) |
| §8.6, §10.8, §12.10, baselines (a missing value raises) | §13.9 (defect rules inside the baselines, D-127) |
| §8.7, ceilings | §13.8 (clean features and clean exposure) |
| §10.9, §12.11, command line | §13.11 |
| §12.9, period check of `Dataset` ($D_i \le 365$) | §13.5 (recorded days up to 448; `Dataset` unchanged) |
| §9, §10.10, §12.12, acceptance | §13.12 (the earlier criteria still hold) |

**Notation.** The symbols of §1 and §12 keep their meaning. A *record* is a
row of the observed data: the original record of a policy or its copy. New
symbols (local ones are defined where they are used):

| Symbol | Meaning |
| --- | --- |
| $p$ | `missing_rate` (§13.6) |
| $\rho$ | `error_rate` (§13.4) |
| $\delta$ | `duplicate_rate` (§13.7) |
| $\varepsilon$ | `exposure_error_rate` (§13.5) |
| $x_i$, $\tilde x_i$ | clean and observed features of policy $i$ ($\tilde x_i$ is the `X` row of its original record) |
| $D_i$, $\tilde D_i$ | clean and recorded day counts; $e_i = D_i/365$, $\tilde e_i = \tilde D_i/365$ the clean and recorded exposure |
| $u^\text{sel}$, $u^\text{form}$, $u^\text{val}$ | the uniforms of the three spawned children of an error or exposure stream (§13.2) |
| $\mathcal F_c$ | the ordered list of error forms of column $c$ (§13.4) |
| $O_i$ | overlap days of an `overlap` artefact, $1 \le O_i \le 83$ (§13.5) |
| $b$ | a missingness block (§13.6) |
| $U_{ib}$ | the $i$-th uniform of `corruption/missing/<b>` |
| $\psi_b(i)$, $\pi_{ib}$, $M_{ib}$ | tilt, missingness probability $\pi_{ib} = p\,\psi_b(i)$ and mask $M_{ib} = \mathbb 1[U_{ib} < \pi_{ib}]$ (§13.6) |
| $\mathcal P$ | the canonical population: the law of one policy's features and start day at `covariate_drift` 0 (§13.6) |
| $F_V$, $r_V$ | CDF of a variable $V$ under $\mathcal P$ and its centred mid-rank $r_V(v) = F_V(v^-) + F_V(v) - 1$ (§13.6) |
| $\kappa_\text{M}$, $\sigma_b$ | MNAR strength 0.8 *(prov.)* and the direction $\pm 1$ of block $b$ (§13.6) |
| $B_i$ | copy flag of policy $i$ (§13.7) |
| $n_\text{copy}$, $n_\text{rec}$ | number of copies $\sum_i B_i$, and number of records $n_\text{rec} = n + n_\text{copy}$ of the observed data |
| `COPY_ID_OFFSET` | $10^9$: the id of the copy of policy $i$ is $10^9 + i$ (§13.7) |
| $\mathcal U_i$ | every corruption uniform at position $i$ (§13.3) |

Letters with another meaning elsewhere: $p$ alone is `missing_rate` here,
not the tail probability of §10.1 or the Tweedie power of §10.7; $\rho$
alone is `error_rate` in §13, and `freq_sev_dependence` is written out by
name ($\rho_j$ of §4.4 and $\rho_c$ of §12.5 keep their subscripts); $q$
stays `step_share`; $\delta$ is not $\delta_{v,l}$ of §8.4; $\varepsilon$ is
not the normal draw $\varepsilon_j$ of §4.4 or of the copula of §12.5;
$\pi_{ib}$ has two subscripts, while $\pi_r$ and $\pi_b$ keep their meaning
of §4; $M_{ib}$ has two subscripts, while $M$ alone stays the number of
claims (§2); $B_i$ is not the Beta draw $B$ of §4 and §4.5; $\kappa_\text{M}$
is not the level trend $\kappa$ of §12.8; $r_V$ with a variable subscript is
a mid-rank, while $r$ alone stays the inflation; $\sigma_b$ is a sign, like
$\sigma_k$ of §5.4; in §13.4, $b$ is the last digit of a value, not a block;
$R$ stays the reference sample.

### 13.1 Knobs (v0.4) and validation

Decisions: D-133, D-131 (owner: `exposure_error_rate`), D-130 (owner: the
`n_policies` bound), D-136. Five knobs are appended to `KNOB_NAMES` after
`inflation`, in this order; `KNOB_NAMES` grows from 24 to 29 names. Each
default switches its defect off. The presets of levels 0–3 use the
defaults, so their resolved knobs gain five keys and nothing else changes.

| Knob | Kind | Valid values | Default | Unit | Meaning |
| --- | --- | --- | --- | --- | --- |
| `missing_rate` | observation | $[0, 0.5]$ | 0.0 | eligible cell (§13.6) | $p$: for every eligible column, the probability that a policy's cell is missing; exactly $p$ on average over $\mathcal P$ (§13.6) |
| `missing_mechanism` | observation | `"MCAR"`, `"MAR"`, `"MNAR"` | `"MCAR"` | — | how the probability depends on the policy (§13.6); no effect at $p = 0$ |
| `error_rate` | observation | $[0, 1]$ | 0.0 | eligible cell (§13.4) | $\rho$: the probability that an eligible cell is selected for an input error (§13.4) |
| `duplicate_rate` | observation | $[0, 1]$ | 0.0 | policy | $\delta$: the probability that a policy has one zero-claim copy record (§13.7) |
| `exposure_error_rate` | observation | $[0, 1]$ | 0.0 | policy | $\varepsilon$: the probability that a policy's recorded exposure is an artefact (§13.5) |

An *observation knob* changes the observed records only. The world, $R$,
β₀, the clean portfolio (features, exposure, start days), the truth, Θ, the
counts, the claims table and both splits (as sets of policies) do not depend
on it. Test: the observation knobs join the parametrisation of
`tests/test_world.py::test_world_does_not_depend_on_the_portfolio_knobs`,
for example `{"missing_rate": 0.5, "missing_mechanism": "MNAR",
"error_rate": 1.0, "duplicate_rate": 1.0, "exposure_error_rate": 1.0}`.
That test compares the components, the reference statistics, β₀, sd_eta, λ
and $R$, not `World.to_dict()`, which holds the knobs.

- **Coercion** follows §5.7 and §12.1. The four rates are real knobs: Python
  and numpy integers and floats are accepted; `bool` and strings raise
  `TypeError` (`missing_rate must be a real number, got '0.1' (str)`); NaN
  and ±inf raise `ValueError` (`missing_rate must be a finite number, got
  nan`), as for every real knob (`config._as_float`); a value outside its
  range raises `ValueError` with the message of §12.1, for example
  `missing_rate must be in [0, 0.5], got 0.7`.
- **`missing_mechanism`** is a `str`, exactly one of
  `config.MISSING_MECHANISMS = ("MCAR", "MAR", "MNAR")`, and case-sensitive,
  like `severity_family` (§10.1). A `numpy.str_` is stored as a plain `str`.
  A non-string raises `TypeError` (`missing_mechanism must be a str, 'MCAR',
  'MAR' or 'MNAR', got 3 (int)`). Another string raises `ValueError` with
  the closest mechanism: the one that maximises
  `difflib.SequenceMatcher(None, value.upper(), mechanism).ratio()`, the
  first on a tie (`missing_mechanism must be 'MCAR', 'MAR' or 'MNAR', got
  'mnar' (did you mean 'MNAR'?)`). The knob is always
  validated and recorded in the card, and has no effect at $p = 0$, like
  `tail_alpha` at `tail_prob` 0.
- **Order of the checks** (`resolve_knobs`): the order of §12.1, then, as a
  fifth step, the five v0.4 knobs in knob order. There is no
  cross-constraint: every mechanism is valid with every rate, 0 included.
- **`FUTURE_KNOBS`** becomes empty. The mechanism stays: a knob of a later
  version still raises `NotImplementedError` whenever it is present (D-024),
  and the unknown-key hint still names it. With no such knob left, the tests
  exercise the mechanism by monkeypatching `FUTURE_KNOBS`, as
  `tests/test_rng.py` patches `STREAMS`. Examples that used `missing_rate`
  as the knob of a later version (§12.1) use a patched entry or none.
- **`n_policies` bound** (D-130). `make_task` raises `ValueError` when
  `duplicate_rate` > 0 and `n_policies` ≥ `COPY_ID_OFFSET` = $10^9$, so that
  a copy id never equals an original id (§13.7). The check comes after
  `resolve_knobs`, `check_n_policies` and the two seed checks, before any
  stream is used; the message names `n_policies`, the bound and
  `duplicate_rate`, and gives the value of `n_policies`, for example "n_policies
  must be below 1000000000 when duplicate_rate > 0 (copies get the ids
  1000000000 + policy_id), got 1000000000". `check_n_policies` itself is
  unchanged. The check is the public helper
  `insbench.config.check_copy_ids(n_policies, knobs)`, next to
  `check_n_policies`; `make_task` and the pre-validation of `insbench
  generate` both call it, so the command line reports a violation like any
  other knob error (exit status 2) before it checks the output directory.
- **`list_levels()`** gains five columns after `inflation`, in knob order:
  `missing_rate` (float64), `missing_mechanism` (object, a `str`;
  `_OBJECT_KNOBS`), `error_rate`, `duplicate_rate` and
  `exposure_error_rate` (float64). Rows 0–3 hold the defaults (0.0 and
  `"MCAR"`). Row 4 holds the level-4 preset with `available` True, and
  `check_level(4)` returns 4 (§13.10). `insbench levels` prints the five new
  lines per level.

### 13.2 Streams (v0.4)

Decision: D-134. Every v0.4 stream is a sub-stream of the sample root
`corruption`, registered since v0.0 (§2). No root is added, so
`rng.STREAMS` and `rng_raw_streams.json` stay byte-identical. A stream that
needs three draws spawns three children (`Generator.spawn(3)`, §2) and
makes one draw with each, in the order select, form, value.

| Stream | Domain | Draws, in order | Created iff | Used for |
| --- | --- | --- | --- | --- |
| `corruption/errors/<column>` | sample | three spawned children (select, form, value), one `random(n)` each | $\rho > 0$ and `<column>` is an eligible column present in `X` (§13.4) | $u^\text{sel}_{ic}$: the cell is selected iff $u^\text{sel}_{ic} < \rho$; $u^\text{form}_{ic}$: its form; $u^\text{val}_{ic}$: the substituted digit or the direction of a wrong level |
| `corruption/exposure` | sample | three spawned children (select, form, value), one `random(n)` each | $\varepsilon > 0$ | artefact iff $u^\text{sel}_i < \varepsilon$; its form; the overlap $O_i$ (§13.5) |
| `corruption/missing/<block>` | sample | one `random(n)` | $p > 0$ and the block has a column in `X`: `licence`, `history`, `vehicle`, `location` always, `auxiliary` iff `n_noise_features` > 0 | $U_{ib}$ of the mask $M_{ib}$ (§13.6) |
| `corruption/duplicates` | sample | one `random(n)` | $\delta > 0$ | the copy flag $B_i = \mathbb 1[u_i < \delta]$ (§13.7) |

- A stream is created only when it is used (D-024). Each child draws its
  `random(n)` even when the column's forms do not read it (a column with one
  form never reads $u^\text{form}$; `density` reads neither $u^\text{form}$
  nor $u^\text{val}$), so the draws of a stream do not depend on its forms.
  `observe` creates the streams in this order: the error streams in `X`
  order, `corruption/exposure`, the missing blocks in the order of §13.6,
  `corruption/duplicates`. Each is its own generator, so the order changes
  no value; it fixes what a stream spy sees.
- **Length and index.** Every draw has length $n$ = `n_policies` and is
  indexed by policy: its $i$-th value belongs to policy $i$ (position
  $i - 1$, the original record), at every $\delta$. Copies have no draws of
  their own (§13.7). All are 53-bit uniforms in $[0, 1)$.
- **Prefix stability.** Every rule of §13.4–§13.7 maps policy $i$'s own
  uniforms and clean values to its records, and a copy follows its original.
  So the records of the first $m$ policies of a task are the first records
  of the same task with $n \ge m$ policies, ids and dtypes included (dtypes
  depend on the knobs only, §13.6).
- **Nesting across rates.** Every flag is $\mathbb 1[u < \text{rate}]$ on a
  uniform that does not depend on the rate, and no form or value reads the
  rate. For one `seed` and fixed other knobs:
  - the cells in error at $\rho_1 < \rho_2$ are a subset of those at
    $\rho_2$, with the same erroneous values;
  - the artefacts at $\varepsilon_1 < \varepsilon_2$ are a subset, with the
    same recorded exposure;
  - the copies at $\delta_1 < \delta_2$ are a subset, with the same ids;
  - the cells missing at $p_1 < p_2$ are a subset, for a fixed mechanism
    ($p_1\psi \le p_2\psi$ holds in floating point, as a correctly rounded
    product is monotone); the three mechanisms share the same $U_{ib}$.

  This is the coupling of `dependence_strength` (D-055); curves over a rate
  compare the same policies.
- **Independence.** No input of `observe` depends on `dgp_seed` (§13.3), so
  tasks that share `seed` and the portfolio and defect knobs share their
  observed records (sample streams depend on `seed` alone, D-008). Each
  defect reads its own streams and the clean values only, so the selected
  error cells and their values, the artefacts, the masks and the copy flags
  each do not depend on the other defect knobs; only the final observed cell
  combines them (a missing cell shows NaN whatever its error, §13.3). The
  error streams are per column and the masks do not read `vehicle_model`,
  `postcode` or `aux_*` (§13.6), so the observed values of the existing
  columns do not depend on `n_noise_features` or on the hc counts; the
  `vehicle` (`location`) mask covers `vehicle_model` (`postcode`) when
  present, and the `auxiliary` mask covers whichever `aux_*` exist. MCAR
  masks are paired across $d$ and $\xi$; MAR and MNAR masks follow the
  values of their drivers.
- **Collision test.** The crc32 collision test of `tests/test_rng.py` gains
  the new sub-names `errors`, `missing`, `duplicates`, `licence`, `history`,
  `vehicle`, `location` and `auxiliary`. The column names and `exposure` are
  sub-names already. Select, form and value label spawned children (spawn
  indices 0, 1, 2 appended to the parent's key by `SeedSequence.spawn`, §2),
  not named sub-streams with a crc32 key, so, unlike the list of the design
  synthesis, they are not part of the test (D-134).
- **Cost.** Draw per column or block, never an $(n, k)$ matrix of uniforms;
  build the observed `X` by a shallow copy that replaces only the changed
  columns (§13.3). The budget is checked by `benchmarks/generation.py` at
  level 4 (§13.12).

### 13.3 Pipeline and the observation layer

Decision: D-135; D-126 (owner) for what the task hands out.

```text
knobs ─validate─▶ world ─▶ start days ─▶ portfolio ─▶ truth ─▶ claims ─▶ clean Dataset ─▶ observation layer ─▶ task ─▶ report
                                          x, D          λ, μ     Θ, N,                  x̃, D̃, copies          splits      metrics vs clean
                                                                 amounts                (reads no N, Θ,       by policy   λ, μ, pp, with
                                                                                        amounts or truth)                 clean e and N
```

Steps 1–12 of §12.3 are unchanged, except that the `Task` of step 12 is
constructed after step 13; step 12 builds the clean `Dataset` exactly as in
v0.3. New step 13:

```python
observed = (
    corruption.observe(X, days, start_day, knobs=knobs, seed=sample_seed)
    if corruption.has_defects(knobs)
    else None
)
```

with `X` the clean features of steps 4–5 (after any covariate-drift
transport; hc and noise columns joined), `days` the clean int64 day counts
$D_i$ of step 6 (`days_at_risk(exposure)`), and `start_day` the start days
$k_i$ of step 3. `make_task` calls `observe` only on a defect task
(`corruption.has_defects`: a defect knob is positive). Otherwise `observe`
would return `None` and create no stream, so the outputs are identical
either way; skipping the call spares its input checks (about 0.12 s per
1 000 000 policies, measured at level 3). The `Task` is built from the
clean `Dataset` and `observed` (internal keyword `observed=None`, the last
one; §13.8).

**`observe`** (`insbench/corruption.py`; the missingness part in
`insbench/missingness.py`):

- Signature: `observe(X, days, start_day, *, knobs, seed) -> Observed |
  None`, these five parameters and no other. It receives only clean
  observables: never the counts, Θ, amounts, claim offsets or times,
  `lambda_true`, `mu_true`, the world or the split.
- It returns `None` iff $p = \rho = \delta = \varepsilon = 0$; then it
  creates no stream.
- Otherwise, on the $n$ original records, in this order:
  1. **input errors** (§13.4): selections and values read the clean `X`;
  2. **exposure artefacts** (§13.5): read the clean $D$;
  3. **missing values** (§13.6): the masks read the clean `X` and the start
     days; a masked cell becomes NaN, whatever its error;
  4. **duplicates** (§13.7): the copy flags; a copy copies the observed
     record of steps 1–3.
- Reasons for the order:
  - A missing cell has no value to be wrong, so missingness comes after the
    errors and overwrites them.
  - Masks and errors read clean values, so neither depends on the other's
    rate, and both stay nested (§13.2). MAR is therefore "MAR given the
    clean anchors and the start day" (§13.6).
  - Errors act on `X` and artefacts on the exposure, so their order is
    immaterial.
  - Errors never write NaN (§13.4) and the clean `X` has none, so the mask
    of an observed dataset is exactly `X.isna()`; no mask is stored.
  - freMTPL2's twins match in the nine features and the exposure (D-132;
    the claimant twins differ only in the claim count), with no evidence of
    near-duplicates, so a copy inherits the defects of its original: it
    needs no draws of its
    own, its content is nested across $\delta$, and the masks and errors
    stay functions of the $n$ original records.

**`Observed`** (internal frozen dataclass in `insbench/corruption.py`; not
exported). Arrays are read-only; position $i - 1$ is policy $i$'s original
record.

| Field | Type | Content |
| --- | --- | --- |
| `X` | `DataFrame`, $n$ rows | observed features $\tilde x$: the clean columns in the clean order; dtypes by §13.6; built from the clean `X` with `copy(deep=False)`, replacing only the changed columns |
| `days` | int64, $(n,)$ | recorded day counts $\tilde D_i$, $1 \le \tilde D_i \le 448$ (§13.5) |
| `exposure` | float64, $(n,)$ | recorded exposure $\tilde e_i = \tilde D_i/365$, one IEEE division |
| `duplicated` | bool, $(n,)$ | copy flags $B_i$ (§13.7) |
| `statistics` | typed counts | the defect counts that §13.11 lays out in `calibration["achieved"]["observed"]` (every key but `recorded_frequency`), as integers per column and form, plus the number of missing eligible cells; `recorded_total_exposure` (a float) is kept at the top level on every defect task, also at $\varepsilon = 0$, since copies alone change it and the card needs it for `recorded_frequency` (the card shows it inside `exposure` only); also, for the tuning screen (§13.10) and the rate tests (§13.12) and not in the card: `selected_cells` (eligible column of §13.4 → number of originals with $u^\text{sel}_{ic} < \rho$, no-ops and later-missing cells included; empty at $\rho = 0$) and `selected_artefacts` (number of policies with $u^\text{sel}_i < \varepsilon$, no-ops included; 0 at $\varepsilon = 0$); never Python strings or per-cell logs |

There is no per-cell code matrix and no per-cell log: which cells differ is
recovered by comparing a dataset with `Task.clean_data` (§13.8). The counts
need no claim count; the card adds the recorded frequency (§13.11). The
`Task` builds its observed records from `Observed` by placing each copy
right after its original (§13.7), and `__reduce__` and `_restore_task`
carry `Observed` (§13.8).

**Oracle safety** (D-135). Let $\mathcal U_i$ be the $i$-th values of every
corruption draw of §13.2. By construction:

- (O1) the records of policy $i$, its original and its copy if any, are a
  deterministic function of $(x_i, D_i, k_i, \mathcal U_i)$;
- (O2) $\mathcal U = (\mathcal U_1, \dots, \mathcal U_n)$ is independent of
  the draws of `frailty`, `claims`, `amounts`, `claim_times` and `split`,
  and the $\mathcal U_i$ are independent across $i$ (streams with distinct
  keys, modelled as independent as everywhere in §2);
- (O3) the split is decided on policies with the v0.3 rules; the training
  part holds every record of its policies and the test part the original
  record of each of its policies, so no training record belongs to a test
  policy (§13.8);
- (O4) evaluation weights test policy $i$ by its clean $e_i$ and compares
  with its clean truth and its clean count $N_i$ (§13.8).

**Claim.** Let $\mathcal G$ be the σ-field generated by every observed record
of both parts (features, recorded exposure, ids, start dates), the counts
and claims of the training part, the clean $(x_i, k_i, D_i)$ of the test
policies, and any randomness independent of the claims. For every test
policy $i$ and every $\mathcal G$-measurable prediction $\hat\lambda_i$ (a
model fitted on the training part and applied to the test part, also
transductively),

$$
\mathbb E\big[d(N_i, e_i\hat\lambda_i) - d(N_i, e_i\lambda_i) \,\big|\, \mathcal G\big]
= 2 e_i\, h(\lambda_i, \hat\lambda_i) = \Delta_i .
$$

*Proof sketch.* Given $(x_i, k_i, D_i)$, the count $N_i$ depends only on
$\Theta_i$ and policy $i$'s claim draws, which are independent of
$\mathcal U$ (O2), of the other policies, and of the split. Every observed
record is a function of the clean values and $\mathcal U$ (O1), and every
training count belongs to another policy (O3). Hence $\mathbb E[N_i \mid
\mathcal G] = \mathbb E[N_i \mid x_i, k_i, D_i] = e_i\lambda_i$, with
$\lambda_i$ the period average under concept drift (D-086). The difference
of unit deviances, $2[N_i\log(\lambda_i/\hat\lambda_i) + e_i(\hat\lambda_i -
\lambda_i)]$, is affine in $N_i$ with $\mathcal G$-measurable coefficients;
substituting the conditional mean gives $\Delta_i$ (§8.1). ∎ The same
argument, with $\mathbb E[\sum_j Y_{ij} \mid \mathcal G] =
e_i\lambda_i\,\texttt{mu\_true}_i$ (the claims table is never corrupted),
gives the identities of §10.7 for severity and pure premium.

So under every split that keeps a policy's records together and weights by
the clean exposure, Excess is still the expected excess observed deviance,
$c^*$ and Score keep their meaning, and `Oracle` (the clean truth by id,
§13.8) scores exactly 1 on observed parts. Nothing in `metrics` changes.
What the defects change is the attainable optimum: a model sees
$\tilde x_i$, not $x_i$, so no model of the observed records reaches Score
1, and Excess charges it for the information the defects destroy. The zero
claim count of a copy (§13.7) is a defect of the training data that does
not depend on $N$, so it does not touch the identity.

**What breaks otherwise.**

- *A training record that depends on $N_i$* (a training record that
  carries the claims of test policy $i$, such as its original record or an
  exact copy with its claims, or a mechanism that reads test claims). Then
  $\hat\lambda_i$ depends on $N_i$, and, given
  $(x_i, k_i, D_i)$,

  $$
  \mathbb E\big[d(N_i, e_i\hat\lambda_i) - d(N_i, e_i\lambda_i)\big]
  = 2 e_i\,\mathbb E\big[h(\lambda_i, \hat\lambda_i)\big] - 2\operatorname{Cov}(N_i, \log\hat\lambda_i) ,
  $$

  that is, the expected observed excess is the expected Excess minus
  $2\sum_i \operatorname{Cov}(N_i, \log\hat\lambda_i)/\sum_i e_i$. A model
  that memorises training counts has a positive covariance: it looks better
  in observed deviance (`Report.observed_deviance` is optimistic) while its
  Excess against the truth is unchanged or worse. Excess stays a divergence
  from the truth but stops being the expected out-of-sample loss. A
  zero-claim copy of a test policy would not break the identity: its
  content is a function of $(x_i, D_i, k_i, \mathcal U_i)$, not of $N_i$
  (§13.7). Copies of test policies are left out of both parts so that each
  policy belongs to one part only.
- *Recorded exposure as the weight.* With $\tilde e_i \ne e_i$ the expected
  deviance difference is $2[e_i\lambda_i\log(\lambda_i/\hat\lambda_i) +
  \tilde e_i(\hat\lambda_i - \lambda_i)]$, not $2\tilde e_i h(\lambda_i,
  \hat\lambda_i)$, because the counts were drawn with $e_i$. Hence the
  clean exposure (O4).
- *Outcome-dependent mechanisms* (excluded). For any σ-field $\mathcal G$
  that contains $(x_i, k_i, D_i)$,

  $$
  \mathbb E\big[d(N_i, e_i\hat\lambda_i) - d(N_i, e_i\lambda_i) \,\big|\, \mathcal G\big]
  = 2 e_i h(\lambda_i, \hat\lambda_i) + 2\big(\mathbb E[N_i \mid \mathcal G] - e_i\lambda_i\big)\log\frac{\lambda_i}{\hat\lambda_i} .
  $$

  Masks, errors and artefacts act on the original record, which is the
  test record of a test policy. If one of them carried information on
  $N_i$, $\Theta_i$ ($\mathbb E[N_i \mid x_i, \Theta_i] =
  e_i\lambda_i\Theta_i$), the amounts (correlated with $N$ and Θ when
  `freq_sev_dependence` ≠ 0) or the claim times, the second term would not
  vanish and could be negative: a predictor could beat the oracle in
  observed deviance, and λ would stop being the Bregman minimiser among
  observed-data predictors. Examples: a claim that triggers a file review
  that fills every field, an exposure corrected after a claim, records
  re-keyed because they have claims. They are also unrealistic for pricing:
  the claims of a period do not exist when its price is set. A
  claim-dependent copy flag alone would be admissible, since copies stay in
  training parts (O3) and a training policy's claims are in $\mathcal G$;
  it is not offered, as freMTPL2's twins are claim-free (§13.7). MNAR on λ
  (a function of $x$ and the period) would be oracle-safe, but is not
  offered (§13.6, §11).

**Checks** (D-143): an AST test that `insbench/corruption.py` and
`insbench/missingness.py` import none of `insbench.claims`,
`insbench.severity`, `insbench.metrics` and `insbench.world`; a signature
test that `observe` has exactly the five parameters above; and a structural
test that replaces the Monte Carlo test of the designs: regenerating a task
with another `frailty_var`, `target_freq` or severity knobs (Θ, the counts
and the amounts change; no portfolio stream does) gives bit-identical
observed `X`, recorded exposure and copy flags. Excess itself needs no
Monte Carlo test: for a fixed prediction the identity holds whatever the
records are.

### 13.4 Input errors

Decisions: D-137; D-132 (owner: sources). Input errors model a validated
entry system: values stay in their logical range except two sentinels and
the density unit error, and labels stay in their category list.

**Eligible columns** (for errors), in `X` order: `driver_age`,
`licence_years`, `bonus_malus`, `vehicle_age`, `vehicle_power`,
`vehicle_brand`, `fuel`, `region`, `density`, then `vehicle_model` iff
present and `postcode` iff present (9, 10 or 11 columns). Never eligible:

- `area`: a stored code, assigned from the true density at underwriting and
  not recomputed, so a `density` error leaves the two inconsistent (a
  realistic, detectable cue);
- `aux_*`: noise carries no signal, and errors there would make the effect
  of $\rho$ depend on `n_noise_features`;
- every field outside `X` (`policy_id`, exposure, `claim_count`,
  `start_date`, the claims table); exposure has its own knob (§13.5).

**Selection.** Cell $(i, c)$ is selected iff $u^\text{sel}_{ic} < \rho$, from
the select child of `corruption/errors/<c>`. Cells are selected
independently, so a record may carry several errors; the unit is the cell,
like `missing_rate`, so each column's error share is $\rho$ whatever the
number of eligible columns. A selected cell takes the form with index

$$
f_{ic} = \min\big(|\mathcal F_c| - 1,\ \lfloor |\mathcal F_c|\, u^\text{form}_{ic} \rfloor\big)
$$

in its column's list $\mathcal F_c$ (equal shares *(prov.)*; an IEEE product
and floor; the minimum never binds, since $\lfloor m(1 - 2^{-53}) \rfloor =
m - 1$ for $m \le 83$):

| Column | dtype | $\mathcal F_c$, in order ($f_{ic} = 0, 1, 2$) |
| --- | --- | --- |
| `driver_age` | int64 | `substitution`; `sentinel` (99) |
| `licence_years` | int64 | `substitution` |
| `bonus_malus` | int64 | `substitution`; `default` (100) |
| `vehicle_age` | int64 | `substitution`; `default` (0); `sentinel` (99) |
| `vehicle_power` | int64 | `substitution` |
| `density` | float64 | `unit` (the factor 100 *(prov.)*) |
| `vehicle_brand`, `fuel`, `region`, `vehicle_model`, `postcode` | categorical | `wrong_level` |

The names in code font are the form names of the card (§13.11).

**Forms.**

- **Substitution** (a mistyped last digit, rejected by validation if out of
  range and folded back into it). For an integer value $v \ge 0$ with
  logical range $[lo, hi]$, $lo$ = `int(portfolio.FEATURE_RANGE[c][0])`
  and $hi$ = `int(portfolio.FEATURE_RANGE[c][1])` (the table holds floats),
  in int64 arithmetic:

  $$
  b = v \bmod 10,\quad
  j = \min\big(8, \lfloor 9\,u^\text{val}_{ic} \rfloor\big),\quad
  b' = (b + 1 + j) \bmod 10,\quad
  v' = v - b + b' ,
  $$

  then $v' \leftarrow v' - 10$ if $v' > hi$, and $v' \leftarrow v' + 10$ if
  $v' < lo$. Properties, checked exhaustively over the five ranges: $lo \le
  v' \le hi$, $v' \ne v$, $|v' - v| \le 9$, and the nine values of $j$ give
  nine distinct $v'$ (each with probability 1/9). A substitution is never a
  no-op.
- **Default** *(prov.)*: `bonus_malus` becomes 100, the entry coefficient of
  the French scale (CRM 1.00) that a system assigns when the previous
  insurer's record is missing; `vehicle_age` becomes 0, a missing
  first-registration date defaulted to the policy year. Both lie in the
  logical range and cannot be detected row by row.
- **Sentinel**: `driver_age` and `vehicle_age` become 99, outside their
  ranges (90 and 30): freMTPL2's `DrivAge` and `VehAge` show isolated
  spikes at 99 and 100 after a smooth tail (D-132); 99 alone is used.
- **Unit** (`density`) *(prov.)*: $\tilde v = v / 100$, people per hectare
  instead of per km², one IEEE division; $\tilde v \in [0.01, 300]$, never
  0. Never a no-op.
- **Wrong level** (a drop-down or one-key slip): with $L$ the number of
  categories of the column and $\gamma$ the code of the clean label,
  $\gamma' = (\gamma + s) \bmod L$ with $s = -1$ if $u^\text{val}_{ic} <
  1/2$ and $s = +1$ otherwise (equal shares *(prov.)*): the previous or
  next label of the category list, cyclically. In code $\gamma'$ =
  `numpy.mod(codes.astype(numpy.int64) + s, L)`, non-negative for $L > 0$
  (pandas chooses the code dtype, §12.3, so the arithmetic does not use
  it). The column is rebuilt with
  `pandas.Categorical.from_codes(codes, dtype=<the clean CategoricalDtype>)`,
  which keeps the categories and the `ordered` flag. $L \ge 3$ for every
  eligible categorical, so a wrong level is never a no-op; for `fuel` it is
  uniform over the two other levels. The labels of `vehicle_model` and
  `postcode` are brand- and region-major (§12.4, §12.5), so the neighbour
  is almost always in the same brand or region and crosses into the next
  one only at a block boundary.

**No-ops.** A default or sentinel equal to the clean value (a clean
`bonus_malus` 100 or `vehicle_age` 0 under the default) leaves the cell
unchanged; it is not counted as an error. Sentinels never equal a clean
value. A no-op cell still counts as *selected*: `Observed.statistics`
counts selected cells separately (`selected_cells`, §13.3), for the tuning
screen of §13.10.

**What errors never do** (D-137): write NaN or ±inf, write a label outside
the category list, or change a column's dtype, category list or `ordered`
flag. So the observed `X` has the clean schema (the float64 conversion of
§13.6 is a function of $p$, not of the errors), `X.isna()` stays the mask,
and every observed value lies in:

| Column | Observed values |
| --- | --- |
| `driver_age` | $[18, 90] \cup \{99\}$ |
| `licence_years`, `bonus_malus`, `vehicle_power` | their logical ranges $[0, 72]$, $[50, 230]$, $[4, 15]$ |
| `vehicle_age` | $[0, 30] \cup \{99\}$ |
| `density` | $[0.01, 30\,000]$ (values below 1 only from the unit error) |
| categoricals | their category lists |

`bonus_malus` and `density` stay positive, so every transform of §5.1 is
defined. `World.lambda_true` is never called on observed features (the truth
is computed before step 13).

**Side effects.** Logical inconsistencies are not generated separately; they
arise from the errors and are counted on the final observed records (both
cells observed): `licence_years` > `driver_age` − 18 (from errors in either
column); `area` ≠ the area of the observed `density` (a unit error changes
the area class unless the clean density is below 50); a `vehicle_model`
whose brand is not the observed `vehicle_brand` (a wrong brand, or a
wrong model at a brand boundary); a `postcode` outside the observed
`region` (a wrong region, or a wrong postcode at a region boundary). The
clean data have none of them. The reference mappings come from the tables,
never from the labels' text (as in §12.10): the area of an observed
density is `portfolio._area_codes(density)` (thresholds 50, 200, 500, 2000,
10 000, `side="right"`), the rule that built `area`, so a density below 1
has area A; the brand of a model is its catalogue brand
(`vehicle_model_catalogue(n_vehicle_models).brand_codes`, equal to its label
prefix); the region of a postcode is its `region` in
`geography.postcode_table(n_postcodes)`.

**Counts.** `observe` counts, over the $n$ original records and on their
final observed values, the changed cells by column and form, the
out-of-range values and the four side-effect inconsistencies; the card
reports them as `calibration["achieved"]["observed"]["errors"]`, defined in
§13.11.

### 13.5 Exposure artefacts

Decisions: D-131 (owner: the knob; recorded exposure above 1), D-138,
D-132 (owner: sources), D-139 (the level-4 value). An artefact changes the
*recorded* exposure of a policy; its time at risk, its claims and its truth
stay those of the clean period $D_i$. Artefacts only enlarge the exposure.

**Selection and forms.** Policy $i$ has an artefact iff $u^\text{sel}_i <
\varepsilon$ (children of `corruption/exposure`), with form index
$f_i = \min(1, \lfloor 2\,u^\text{form}_i \rfloor)$ (equal shares *(prov.)*):

| $f_i$ | Form | Recorded days $\tilde D_i$ | No-op when |
| --- | --- | --- | --- |
| 0 | `full_term` *(prov.)*: a short period recorded with the annual term | 365 | $D_i = 365$ |
| 1 | `overlap`: the recorded period extended by $O_i$ days of an adjacent term whose claims are not in the record | $D_i + O_i$, $O_i = 1 + \min\big(82, \lfloor 83\, u^\text{val}_i \rfloor\big)$ | never |

Without an artefact $\tilde D_i = D_i$. Then $\tilde e_i = \tilde D_i/365$,
one IEEE division, as for $e_i$.

- **Range.** $1 \le D_i \le \tilde D_i \le 448$, so $e_i \le \tilde e_i \le
  448/365 \approx 1.2274$. The clean exposure stays in $(0, 1]$; the
  recorded exposure lies in $(0, 448/365]$ (D-131 amends the overview's
  property row, knob table and glossary accordingly).
- **Claims stay inside the recorded period.** Every claim offset is at most
  $D_i - 1 \le \tilde D_i - 1$, so every claim date lies in $[\text{start},
  \text{start} + \tilde D_i - 1]$. The period check of `Dataset` (§12.9)
  recovers $\tilde D_i$ exactly: $\max(1, \lfloor 365\,\tilde e_i + \frac12
  \rfloor) = \tilde D_i$ for every $\tilde D_i = 1..448$ (checked). So the
  observed datasets of a task pass `Dataset` unchanged. The start date is
  never changed; a recorded period may end after 2026-12-30 (the bound of
  §12.8 holds for the clean periods).
- **Why these forms.** freMTPL2's exposures above 1 have a mean excess of
  0.114 years (D-132); `overlap` matches it: $O_i$ is uniform on 1..83
  (D-131), with mean 42 days = 0.1151 years for a full-year record, close
  to freMTPL2's mean excess (the mean excess of the model's records above 1
  is 0.1085 years at level 4, below). `full_term` has no source. The
  designs' `hundredths` form (rounding up to 0.01 year, a near no-op) and
  `two_terms` form (a whole extra year, far more excess exposure than
  freMTPL2 shows) are dropped. Forms that shrink
  the exposure (rounding down, zero exposure, an unrecorded cancellation)
  would put claims outside the recorded period or give zero exposure; they
  are not in v0.4 (§11).
- **Effect on the recorded total.** At `full_year_share` 0.25,
  $\mathbb E[\tilde D_i - D_i] = \varepsilon\big(\tfrac12\mathbb E[365 -
  D_i] + \tfrac12 \cdot 42\big) = 101.85\,\varepsilon$ days against
  $\mathbb E[D_i] = 203.31$ days, so the recorded total exposure is inflated
  by about $0.501\,\varepsilon$ (relative).
- **Counts.** The number of original records per form whose recorded days
  differ from the clean days, and the recorded total exposure:
  `calibration["achieved"]["observed"]["exposure"]` (§13.11).

**The level-4 value of $\varepsilon$** (D-138, D-139). $\varepsilon$ is set
so that the expected share of records with $\tilde e > 1$ equals freMTPL2's
share of rows with exposure above 1, 0.181 % (D-132). Only `overlap` can
exceed 1 (`full_term` gives exactly 1), and it does iff $D_i + O_i \ge 366$.
With $\pi_\text{full}$ = `full_year_share`, the law of $D$ of §4.5 and $O$
uniform on 1..83, independent of $D$:

$$
\Pr(\tilde e_i > 1) = \frac{\varepsilon}{2}\, P_{>1},
\qquad
P_{>1} = \Pr(D_i + O_i \ge 366) = \pi_\text{full} + (1 - \pi_\text{full})\sum_{d = 283}^{364} P_\text{part}(d)\,\frac{d - 282}{83},
$$

$$
P_\text{part}(d) = I_{d/364}(0.9, 1.3) - I_{(d-1)/364}(0.9, 1.3),
$$

the pmf of the partial term $d = 1 + \min(363, \lfloor 364 B \rfloor)$, $B
\sim \text{Beta}(0.9, 1.3)$ ($I$ the regularised incomplete beta function,
`scipy.special.betainc`); $(d - 282)/83 = \Pr(O_i \ge 366 - d)$.
Equivalently, $P_{>1} = \pi_\text{full} + \frac{1 - \pi_\text{full}}{83}
\sum_{o=1}^{83}\big[1 - I_{(365 - o)/364}(0.9, 1.3)\big]$. The share among all
records equals the share among the originals in expectation, since a copy
repeats its original's $\tilde e$ and the copy flags are independent of the
artefacts. Hence

$$
\varepsilon^* = \frac{2 \times 0.00181}{P_{>1}} .
$$

At level 4, $\pi_\text{full} = 0.25$ (§13.10): the sum is 0.0559829,
$P_{>1} = 0.2919872$ (a simulation of $4 \times 10^6$ exposures gives
0.29199 ± 0.00023), and $\varepsilon^* = 0.0123978$. The preset takes
**0.0124** (three significant digits), whose expected share is 0.18103 %. A
test recomputes $P_{>1}$ from `scipy.special.betainc`. The mean excess of
the records above 1,

$$
\frac{\mathbb E[\tilde D_i - 365 \mid \tilde D_i > 365]}{365}
= \frac{42\,\pi_\text{full} + (1 - \pi_\text{full})\sum_{d=283}^{364} P_\text{part}(d)\,(d - 282)(d - 281)/166}{365\, P_{>1}} ,
$$

is 0.1085 years at $\pi_\text{full} = 0.25$ (freMTPL2: 0.114; a consistency
check, not a target); 85.6 % of these records are full-year policies.
$P_{>1}$ depends only on `full_year_share`; exposure does not drift
(§12.8). $\varepsilon$ is not raised by the level-4 tuning rule (§13.10).

### 13.6 Missing values

Decisions: D-136; D-126 (owner: dtypes); D-132 (owner: provisional
constants). Missingness comes by **source block**: a source (a registration
lookup, a geocoding) fails as a whole, so the present columns of a block are
missing together. The **eligible columns** (for missingness) are the
present columns of the five blocks, that is every column of `X` except the
two anchors.

**Blocks**, in this order (columns in `X` order; only present columns):

| Block $b$ | Columns | MNAR driver $v_{ib}$ (clean) | $\sigma_b$ | Story *(prov.)* |
| --- | --- | --- | --- | --- |
| `licence` | `licence_years` | `licence_years` | −1 | novice licences are captured less often |
| `history` | `bonus_malus` | `bonus_malus` | +1 | applicants with a malus withhold the previous insurer's record |
| `vehicle` | `vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `vehicle_model` | `vehicle_age` | −1 | new vehicles are not yet in the registry |
| `location` | `density`, `area`, `postcode` | `area` (codes A = 0 … F = 5) | −1 | rural addresses fail to geocode |
| `auxiliary` | `aux_01` … `aux_k` | none ($\psi = 1$ under MNAR) | — | enrichment fields from one source |

- **Anchors.** `driver_age` and `region` are never missing: pricing needs
  them, and they anchor MAR. Nothing outside `X` is ever missing
  (`policy_id`, exposure, `claim_count`, `start_date`, the claims table).
- The `history` block is kept *(prov.)*: a missing record also appears as
  the error default 100 (§13.4).
- `area` goes missing with `density` (an `area` without `density` would
  reveal part of the missing value). The other columns of `vehicle` and
  `location` are missing because of the driver's value, so under MNAR they
  are MNAR too.

**Probability and mask.** For policy $i$ and block $b$ present in `X`, with
$U_{ib}$ the $i$-th value of `random(n)` of `corruption/missing/<b>`:

$$
\pi_{ib} = p\,\psi_b(i), \qquad M_{ib} = \mathbb 1[U_{ib} < \pi_{ib}] ,
$$

one IEEE product and one comparison. $M_{ib} = 1$ makes every present
column of block $b$ NaN in policy $i$'s record.

| `missing_mechanism` | $\psi_b(i)$ | Range |
| --- | --- | --- |
| `"MCAR"` | $1$ | $\{1\}$ |
| `"MAR"` | $1 + \big(r_\text{age}(A_i) + r_\text{reg}(\text{region}_i) + s_\text{start}(k_i)\big)/3$, the same for every block | $(0, 2)$ |
| `"MNAR"` | $1 + \kappa_\text{M}\,\sigma_b\, r_b(v_{ib})$ for `licence`, `history`, `vehicle`, `location`; $1$ for `auxiliary` | $(1 - \kappa_\text{M}, 1 + \kappa_\text{M}) = (0.2, 1.8)$ |

evaluated left to right in float64, with the constants *(prov.)*: the MAR
weights 1/3 each, $\kappa_\text{M} = 0.8$, the directions $\sigma_b$ of the
block table and the three MAR directions below. The drivers are **clean**
values: the clean anchors and the start day for MAR (so the mechanism is
"MAR given the clean anchors and the start day": with $\rho > 0$ an anchor
may be recorded wrongly while its mask reads the clean value, which keeps
the masks independent of $\rho$ and nested, and oracle-safe), and the
block's own clean value for MNAR.

- $r_\text{age}$: the mid-rank of `driver_age` ($A_i$ the clean driver age);
  older drivers miss more (legacy records predate the current systems).
- $r_\text{reg}$: the mid-rank of the region in the order of **decreasing**
  median density (§4.3): R05, R13, R01, R19, R08, R16, R11, R03, R17, R10,
  R20, R06, R14, R04, R12, R18, R07, R15, R02, R09 (medians 2500 … 35, no
  ties); rural regions miss more.
- $s_\text{start}(k) = 1 - (2k + 1)/1826$, $k$ the start day: minus the
  mid-rank of the uniform start day, so $\sum_{k=0}^{1825} s_\text{start}(k)
  = 0$ in exact arithmetic (the `math.fsum` of the 1826 float64 values is
  $-2.2 \times 10^{-16}$; the test bounds it by $10^{-15}$, as for the
  mid-rank tables below); earlier cohorts miss more (data quality improves
  over the window). An IEEE expression, identical on every platform. Under
  MAR the out-of-time test part (the latest cohort) therefore has fewer gaps
  than its training part, a realistic shift; under MCAR and MNAR at $\xi = 0$
  the out-of-time split stays a placebo for the masks.
- $r_b$: the mid-rank of the block's driver; $\sigma_b = -1$ means that low
  values miss more. Directions are mixed on purpose: a missing licence,
  record or vehicle signals higher risk, a missing location lower risk.
- `auxiliary` has $\psi = 1$ under MNAR: noise carries no risk, so own-value
  MNAR on it is uninformative, and its rate is exact under every mechanism.
- Bound: $\psi < 2$ under every mechanism, and $p \le 0.5$, so $\pi_{ib} <
  1$. Each mid-rank lies in $(-1, 1)$ (at least one atom's mass from ±1),
  so $\psi < 2$ also holds in floating point.

**Centred population mid-rank.** For a variable $V$ with CDF $F_V$ under
$\mathcal P$, $F_V(v^-) = \Pr(V < v)$:

$$
r_V(v) = F_V(v^-) + F_V(v) - 1 \in (-1, 1),
\qquad
\mathbb E_{\mathcal P}[r_V(V)] = 0 \text{ exactly.}
$$

Proof: $P(v)\,[F(v^-) + F(v)] = F(v)^2 - F(v^-)^2$, which telescopes to 1
over the support. $r_V$ is non-decreasing and invariant under monotone
transforms, so no transform (such as `log(density)`) has to be chosen. By
linearity $\mathbb E_{\mathcal P}[\psi_b] = 1$ under every mechanism, with
no intercept to solve and no independence of the terms needed, so

$$
\mathbb E_{\mathcal P}[\pi_{ib}] = p \quad\text{for every eligible column.}
$$

**The canonical population $\mathcal P$** is the law of one policy's
features and start day at `covariate_drift` 0. Its marginals do not depend
on $d$ (D-055), `full_year_share`, `n_noise_features` or the hc counts, so
the rate is exact in expectation in every portfolio at $\xi = 0$. The
tables below are its marginals (they do not depend on `dependence_strength`
either: a ghost parent has the parent's marginal, §4). Supports are listed
in the mid-rank order:

| $V$ | Support, in order | pmf $P_V$ |
| --- | --- | --- |
| `driver_age` $A = 18 + j$ | $j = 0..72$ | $I_{(j+1)/73}(2, 3.2) - I_{j/73}(2, 3.2)$ ($I_1 = 1$) |
| `licence_years` $l$ | $0..72$ | $l \ge 1$: $\sum_{j=l}^{72} P_A(18 + j)\, g(j - l)$; $l = 0$: $\sum_{j=0}^{72} P_A(18 + j)\, e^{-j/3}$; $g(m) = e^{-m/3} - e^{-(m+1)/3}$, the pmf of $\lfloor E\rfloor$ |
| `bonus_malus` $v$ | the distinct values of $T$ (§4.1), ascending | $\sum_{l=0}^{72} P_L(l) \sum_{k=0}^{8} P_K(k \mid l)\,\mathbb 1[T[\min(13, l), k] = v]$; $P_K(k \mid l)$ = `scipy.stats.poisson.pmf(k, μ_l)` for $k < 8$ and $P_K(8 \mid l)$ = `scipy.special.pdtrc(7, μ_l)` $= \Pr(\text{Poisson}(\mu_l) \ge 8)$ (not $1 - \sum_{k<8}$, which cancels to about 8 correct digits), $\mu_l = 0.20 + 0.15\,\mathbb 1[l < 3]$ |
| `vehicle_age` $v$ | $0..30$ | $P_G(v + 1) - P_G(v)$ for $v < 30$; `gammaincc(1.6, 30 / 4.5)` $= 1 - P_G(30)$ for $v = 30$; $P_G(x)$ = `gammainc(1.6, x / 4.5)` |
| `area` (code $k$) | A … F ($k = 0..5$) | $\sum_{r=1}^{20} \pi_r\big[\Phi\big((\ell_{k+1} - m_r)/1.1\big) - \Phi\big((\ell_k - m_r)/1.1\big)\big]$; $\ell_0 = -\infty$, $\ell_1..\ell_5 = \log 50, \log 200, \log 500, \log 2000, \log 10\,000$, $\ell_6 = +\infty$; the clip of §4 to $[1, 30\,000]$ does not affect `area` |
| `region` $r$ | R05, R13, …, R09 (above) | $\pi_r = r^{-0.8} / \sum_{s=1}^{20} s^{-0.8}$ |

($I$ = `scipy.special.betainc`, $\Phi$ = `scipy.special.ndtr`, $m_r$ of
§4.3; the start day needs no table; $j$, $k$, $l$, $\mu_l$, $\ell_k$ and
$g$ are local to this table.) **Construction**, once per process and
cached: with the support $v_1, \dots, v_m$ in the order above and its pmf
$P_1, \dots, P_m$ in float64, form the sequential cumulative sums $C_0 = 0$,
$C_j = C_{j-1} + P_j$, and set

$$
r(v_j) = (C_{j-1} + C_j)/C_m - 1 ,
$$

so that $F(v_m) = 1$ exactly. A policy's mid-rank is a table lookup by
integer index: $A - 18$, $l$, $v$ (vehicle age), the `area` code, the
region's position in the order above, and for `bonus_malus` an int64-indexed
array of length 231 filled at the support values. The tables are not
rounded (D-015 reasoning). Tests: the pmfs are compared with
`population(1.0)` of `tests/test_portfolio.py`, an independent
implementation (its region pmf, in the order R01..R20, permuted to the
order above), with rtol $10^{-14}$; the mid-rank tables are compared with
the construction above applied to those reference pmfs, also with rtol
$10^{-14}$; each table satisfies $|\sum_j P_j\, r(v_j)| < 10^{-15}$. `area` is the location driver
because its pmf has this closed form; a mid-rank of `density` would need the
20-component mixture CDF per policy.

**Reproducibility.** The tables come from `betainc`, `gammainc`,
`gammaincc`, `pdtrc`, the Poisson pmf, `ndtr`, `exp`, `log` and `pow`,
whose last bit may differ between platforms. A mask can then flip only if
$U_{ib}$ lies within about $10^{-16}$ (relative) of $\pi_{ib}$, about
$10^{-9}$ per task: the class of the inverse-CDF comparisons of §2. Golden snapshots pin the masks (§13.11).

**Semantics of $p$.**

- $p = 0$ switches missing values off: no stream, no NaN, no dtype change.
- The expected share of missing cells among the eligible cells is $p$,
  whatever the number of eligible columns; among all cells of `X` it is $p$
  times the eligible share. The share of records with at least one missing
  cell is not controlled: under MCAR it is $1 - (1 - p)^4$, or $1 - (1 -
  p)^5$ when noise features are present (five blocks).
- Range $[0, 0.5]$: $\psi < 2$ keeps $\pi < 1$, and real rating factors are
  rarely mostly empty.
- All blocks have the rate $p$: no source gives relative rates of motor
  rating fields, and equal rates keep the knob exact (block multipliers:
  §11).

**Drift.** Under covariate drift ($\xi > 0$) the drivers move with the
cohort, while the tables stay those of $\mathcal P$, so the rates are exact
only at $\xi = 0$, as `target_freq` is exact only on $R$ (D-056). MAR rates
rise (older drivers); MNAR rates fall (older vehicles, more licence years
and lower bonus-malus, denser locations). A design probe (level 2,
300 000 policies, $p = 0.05$) gave relative changes of the block rates of at
most +3.4 % (MAR) and −6 % (MNAR) at $\xi = 1$, about half that at $\xi =
0.5$. MCAR and the `auxiliary` block under MNAR stay exact. The card reports
the achieved shares (§13.11).

**dtypes** (D-126). The dtype of every observed column is a function of the
knobs and the column, never of the realised masks, so the schema is
prefix-stable and the same for every `seed`:

| Column | dtype at $p > 0$ | Missing value |
| --- | --- | --- |
| `licence_years`, `bonus_malus`, `vehicle_age`, `vehicle_power` | **float64**, even where no value happens to be missing; every value is an exact integer | NaN |
| `vehicle_brand`, `fuel`, `area` (ordered), `vehicle_model`, `postcode` | the clean `CategoricalDtype` (same categories, order and `ordered` flag) | NaN (code −1) |
| `density`, `aux_*` | float64 (unchanged) | NaN |
| `driver_age` (anchor) | int64 (unchanged; never missing; errors keep it integer) | — |
| `region` (anchor) | the clean categorical (never missing) | — |

At $p = 0$ every dtype is v0.3's, also when $\rho$, $\delta$ or
$\varepsilon$ are positive. The float64 columns are built explicitly,
`numpy.where(mask, nan, values.astype(float64))` after the errors, never by
pandas' upcasting on assignment. Users recover the integers with
`X[c].astype("Int64")`; how files store these columns is §13.11. The mask of
an observed dataset is `X.isna()`.

**Counts.** The missing share of the eligible cells, of the records and of
each eligible column, over the $n$ original records:
`calibration["achieved"]["observed"]["missing"]` (§13.11).

### 13.7 Duplicates

Decisions: D-130 (owner), D-126 (owner). A duplicate is the policy record
keyed a second time, apart from its claims: the **zero-claim copy**.
freMTPL2 supports this form (D-132): its exact twins (all fields but the id)
are almost all rows without claims, the duplicate share among rows with
claims being far below that among rows without, so copies that carry their
claims have no support; and at most 1.37 % of the rows with claims have a
zero-claim twin with the same features and exposure.

**Selection.** Policy $i$ has one copy iff $B_i = \mathbb 1[u_i < \delta]$,
$u_i$ the $i$-th value of `random(n)` of `corruption/duplicates`. A policy
has at most one copy, and the flags do not depend on the features, the
claims or any other defect.

**The copy record** of policy $i$ (D-130):

| Field | Value |
| --- | --- |
| `policy_id` | `COPY_ID_OFFSET` + $i$ = $10^9 + i$ (int64) |
| `X` | the observed $\tilde x_i$ of the original record (§13.3), errors and NaN included, the same dtypes |
| `exposure` | the recorded $\tilde e_i$ of the original, artefact included |
| `start_date` | the original's |
| `claim_count` | 0 |
| claims | none |

- **Originals** keep their ids $1..n$, their counts and their claims; the
  claims table of a task's data is that of v0.3 (the same rows, ids, amounts
  and dates). `COPY_ID_OFFSET` is the int constant
  `insbench.corruption.COPY_ID_OFFSET` = $10^9$, documented for users
  (defined in `insbench.config`, which the bound of §13.1 reads, and
  re-exported by `insbench.corruption`);
  $n < 10^9$ (§13.1) keeps every copy id above every original id.
- **Order.** Records are listed policy by policy, each copy right after its
  original, in `Task.data` and in the training parts (§13.8). Ids stay
  unique and a copy has no claim rows, so `Dataset` and D-078 are unchanged.
- **Counting.** `n_policies` (and `Task.n_policies`) is the number of
  distinct policies $n$; the observed data have $n_\text{rec} = n +
  n_\text{copy}$ records, with $\mathbb E[n_\text{copy}] = \delta n$ and a
  copy share of about $\delta/(1 + \delta)$ among the records. The clean
  portfolio, the truth, the counts and the claims are those of the same call
  at $\delta = 0$.
- **Truth of a copy** = its policy's: `lambda_true`, `mu_true` and `pp_true`
  of policy $i$, under the copy's id (§13.8).
- **Split.** Copies appear only in `Task.data` and in training parts; a test
  part holds the original record of each of its policies (D-126, §13.8).
- **Prefix stability and nesting.** Copy ids do not depend on $n$: the
  records of the first $m$ policies, copies included, are the first records
  of the same task with more policies. At $\delta_1 < \delta_2$ the copies
  are a subset with the same ids and content, and the originals keep their
  ids at every $\delta$, so tasks pair by id across $\delta$.
- **What it tests.** A copy adds recorded exposure without claims to its
  policy: a model fitted on all records without deduplicating them
  underestimates the frequency level by a factor of about $1/(1 + \delta)$.
  Every copy is detectable: its id is at least `COPY_ID_OFFSET`, it follows
  its original, and it repeats the original's `X`, exposure and start date.
  Duplicates test deduplication hygiene, not estimation. The copy's count 0
  does not depend on $N_i$, so the identity of §13.3 is untouched.
- **Counts.** $n_\text{rec}$ and $n_\text{copy}$:
  `calibration["achieved"]["observed"]["n_rows"]` and `["n_copies"]`
  (§13.11).

### 13.8 Data model and evaluation

Decisions: D-126 (owner: the data model and public API of tasks with
defects), D-130 (owner: duplicates), D-131 (owner: recorded exposure above
1), D-135 (`Observed`), D-142 (`truth` under defects). This section amends
D-037 for defect tasks only (§13, *Defaults*); every other task follows the
v0.3 code paths of this section, bit for bit.

**Record order.** For $i = 1, \dots, n$: the original record of policy $i$
(id $i$), then its copy if $B_i = 1$ (id `COPY_ID_OFFSET` $+ i$, §13.7).

**What the task keeps.** The clean data of v0.3: $X$, the days $D$ and $e =
D/365$, the counts $N$, the claims (amounts, claim dates), the start days,
λ, `mu_true` and `pp_true`, all indexed by policy. A defect task also keeps
its `Observed` (§13.3): the observed $\tilde X$ ($n$ rows), the recorded
days $\tilde D$ and $\tilde e = \tilde D/365$, and the flags `duplicated`
($n$ booleans). Nothing in the task is ever replaced by an observed value.

**Records.** `Task.data` and both parts of `Task.split` hold records. On a
defect task:

| Field | Original record of policy $i$ | Copy record of $i$ |
| --- | --- | --- |
| `policy_id` | $i$ | `COPY_ID_OFFSET` $+ i$ |
| `X` | row $i$ of $\tilde X$ (§13.4–§13.6) | the same row |
| `exposure` | $\tilde e_i$ (§13.5; in $(0, 448/365]$) | $\tilde e_i$ |
| `claim_count` | $N_i$ (clean) | 0 |
| `claims` | the claims of $i$, as in v0.3 | none |
| `start_date` | the start date of $i$ (clean) | the same date |

- `X` has a fresh `RangeIndex` and the columns of the clean `X` in the same
  order. Its dtypes follow §13.6: the four integer columns `licence_years`,
  `bonus_malus`, `vehicle_age`, `vehicle_power` are float64 iff
  `missing_rate` > 0; categoricals keep their dtype (NaN for a missing
  value); `driver_age` stays int64.
- Counts, claims and start dates are never defective. The claims table of a
  dataset is therefore the v0.3 table of its original records (`claim_id` 1
  to $M$ in policy order, as in §10.4), bit for bit.
- Every `Dataset` invariant of v0.3 holds unchanged, so `Dataset` is not
  changed: ids are unique (copies are offset), each policy with claims has
  `claim_count` claim rows (copies have neither), and every claim date lies
  in the recorded period, because the artefact forms only enlarge the period
  ($\tilde D \ge D$, §13.5). `Dataset` already accepts any finite positive
  exposure.
- `Task.data` returns the $n_\text{rec}$ records in record order, as a new,
  independent `Dataset` on every access (as in v0.3).

**Split** (D-126). The assignment is made on policies with the v0.3 draws,
unchanged: `"random"` uses the uniforms of `split/random` ($n$ draws, one
per policy) and `"out_of_time"` the start days and policy ids of the $n$
policies (§3.1, §12.9). So the set of test policies of a defect task is the
set of the task with the same `seed`, `n_policies` and `test_size` and every
defect knob at 0.

- The **training part** holds every record of its policies, in record order
  (each original followed by its copy, if any). Its `policy_id` is no longer
  increasing.
- The **test part** holds the original record of each test policy, in
  increasing `policy_id`, and nothing else. Copies of test policies are in
  neither part.
- So no record of a test policy is in the training part, the two parts hold
  every *policy* exactly once, and `len(train) + len(test)` = $n_\text{rec}$
  minus the number of copies of test policies. The two claims tables
  together still hold every claim exactly once.
- `test_size` and the size of the test part keep their v0.3 rule, in
  policies ($=$ records of the test part).

**Sizes.** `task.n_policies` is $n$ (as passed to `make_task`; the card's
`n_policies` too). `len(task.data)` is $n_\text{rec}$, which the card
reports as `calibration["achieved"]["observed"]["n_rows"]` (§13.11). On a
task without duplicates the two are equal.

**Identity rule on defect tasks** (amends D-037 for defect tasks only).
`evaluate`, `evaluate_severity`, `evaluate_pure_premium`, `truth`,
`ceilings` and `clean_data` accept a dataset `on` iff, for every row $r$:

1. `policy_id` is an original id $1..n$, or the id of an existing copy
   (`COPY_ID_OFFSET` $+ i$ with $B_i = 1$). The row's policy $i(r)$ is the
   id for an original and the id minus `COPY_ID_OFFSET` for a copy; its
   *position* is $i(r) - 1$.
2. `claim_count` equals the record's count: $N_{i(r)}$ for an original id,
   0 for a copy id.
3. If `on` has start dates, `start_date` equals the policy's start date.

The exposure is **not** compared: evaluation never reads it (below), and the
user's own cleaned exposure (for example capped at 1) must be accepted. The
features are not compared either, as in v0.3. A failure raises `ValueError`
with the v0.3 prefix "the dataset does not belong to this task:", the number
of offending rows, the first one and, for a copy id, the note that a copy
record has `claim_count` 0. On tasks without defects the v0.3 rule (ids,
exposure, `claim_count`, `start_date`) and its messages are unchanged, bit
for bit.

**Evaluation** (D-126). With $P = (i(r) - 1)_r$ the positions of the rows of
`on`, every evaluation reads the clean values of the row's policy:

- `evaluate(pred, on=on)` = `metrics.evaluate(pred, lambda_true=λ[P],
  exposure=e[P], claim_count=N[P])`;
- `evaluate_severity(pred, on=on)` = `metrics.evaluate_severity(pred,
  mu_true=μ[P], lambda_true=λ[P], exposure=e[P], claim_count=N[P],
  claim_policy=repeat(arange(|P|), N[P]),
  claim_amount=amount[_claim_rows(P)])`: each row its policy's claims, in
  the order of the rows;
- `evaluate_pure_premium(pred, on=on, power=power)` =
  `metrics.evaluate_pure_premium(pred, pp_true=_pp_true(P), exposure=e[P],
  claim_count=N[P], total_amount=bincount(repeat(arange(|P|), N[P]),
  weights=amount[_claim_rows(P)], minlength=|P|), power=power)`.

The v0.3 code reads `on.exposure` and `on.claim_count`, also for
`claim_policy` and `total_amount`; on a defect task each of them is
replaced by the clean $e[P]$ and $N[P]$ (with `on.claim_count`, a copy row
would give 0 claims against the $N_i$ rows of `_claim_rows`, and
`metrics` would raise).

Consequences:

- A row whose policy appears several times in `on` (an original and its
  copy, or a bootstrap resample) counts once per row, with its policy's
  clean values (the resample semantics of D-037 and D-078). A copy row
  therefore counts the policy's clean $N_i$, not the record's 0.
- `Report.observed_deviance`, `oracle_observed_deviance`, `total_exposure`,
  `n_claims` and every weight use the clean $e$ and $N$. A user cannot
  reproduce them from the recorded exposure; `task.clean_data(on)` gives the
  clean values (for a dataset without repeated policies, row by row).
- On a task without defects, the identity rule guarantees `on.exposure` =
  $e[P]$ and `on.claim_count` = $N[P]$ exactly, so reading the clean arrays
  gives the v0.3 reports bit for bit.
- The Excess identities of §8.1 and §10.7 hold on every test part (§13.3):
  the observed records of policy $i$ are functions of its clean observables
  $(x_i, k_i, D_i)$ and of the `corruption/*` uniforms only, and no training
  record belongs to a test policy.

**`truth(on)`** (D-142) returns one row per row of `on`, in its order:
`policy_id` = the row's id (a copy keeps its id `COPY_ID_OFFSET` $+ i$),
then `lambda_true`, `mu_true` and `pp_true` of the row's policy. The columns
and dtypes are those of v0.3; on a task without defects the table is v0.3's,
bit for bit. `Oracle` predicts from it (unchanged code), so it scores 1 on
any observed part, copies included.

**`ceilings(on)`** stays on the clean data: the base features of the
policies at $P$ from the clean `X`, λ$[P]$ and $e[P]$ (§8.7).
`Ceilings.n_policies` is `len(on)`. No ceiling of the observed data exists
in v0.4 (§11).

**`Task.clean_data(on)`** (new, public; D-126). The clean data of the
distinct policies of `on`:

1. Check `on` by the identity rule above (the v0.3 rule on a task without
   defects) and compute its positions $P$.
2. Keep the first occurrence of each position: $Q$ = the distinct values of
   $P$ in order of first appearance.
3. Return the dataset that the v0.3 code path builds for $Q$ (`Task._part`):
   `policy_id` $= Q + 1$, the clean `X` rows with the v0.3 dtypes and a fresh
   `RangeIndex`, $e[Q]$, $N[Q]$, the claims of those policies and their start
   dates.

Properties (tested):

- `task.clean_data(task.data)` is bit-identical (every field, dtypes and the
  claims table included) to `twin.data`, where `twin` is the task of the same
  `make_task` call with every defect knob at 0. Likewise
  `task.clean_data(part)` equals the twin's part, for both parts of both
  split kinds.
- For a test part (no repeated policy) `clean_data` is row-aligned with
  `on`, so `task.evaluate(pred, on=test) == task.evaluate(pred,
  on=task.clean_data(test))`, field by field.
- For a dataset with repeated policies (a training part with copies, a
  resample) it has fewer rows than `on`; to score such a dataset, pass `on`
  itself.
- On a task without defects it returns the distinct policies of `on` with
  the task's own values (equal to `on` for a split part or `task.data`).
- It never returns observed values, and it is the only public accessor of
  the clean features of a defect task. There is no `Task.defects` in v0.4
  (§11).

**`repr`.** A defect task adds one line after the `data:` line, which keeps
describing the clean portfolio; for example:

```
  defects: 1,010,000 records (10,000 copies), 61,234 missing cells, 98,765 wrong cells, 12,345 exposure artefacts
```

(from `Observed.statistics`, §13.11: $n_\text{rec}$, $n_\text{copy}$, the
missing eligible cells (§13.6), the changed cells summed over columns and
forms (§13.4), and the changed recorded exposures summed over forms). Tasks
without defects print the v0.3 lines.

**Construction and pickling** (D-135).

- `Task.__init__` gains the internal keyword `observed=None`, placed last;
  existing keyword calls are unchanged.
- It checks an `Observed`: $\tilde X$ has $n$ rows and the columns of the
  clean `X` in order; `days` is int64 with $D_i \le \tilde D_i \le 448$;
  `exposure` equals `days / 365`; `duplicated` is bool of shape $(n,)$; and
  $n < 10^9$ when any policy is duplicated. A violation raises
  `ValueError`.
- `__reduce__` passes `observed` as the last argument of `_restore_task`,
  which passes it on. An unpickled task equals the original in every output.
  Whether the unchanged columns of $\tilde X$ still share their buffers with
  the clean `X` after unpickling is not specified.
- `make_task` builds `Observed` in step 13 (§13.3) and passes it on a
  defect task; on any other task `observed` is `None`. `Task.__init__`
  raises `ValueError` unless `observed` is given exactly when a defect knob
  is positive.

**Unchanged.** `Dataset` (no relaxation of D-078: ids stay unique),
`metrics`, `World` and the reference sample $R$.

### 13.9 Baselines under defects

Decisions: D-127 (owner: the baselines handle defects internally), D-141
(the rules). The rules live in the internal module
`insbench/baselines/_defects.py`. Each rule acts only on a cell or row that
carries a defect, so on data without defects (every task of levels 0–3, and
every task with the defect knobs at 0) every baseline gives its v0.3
results, bit for bit.

**Defects that a baseline sees.** A missing value (NaN in a numeric column,
a missing category in a categorical), an *invalid* value, and a recorded
exposure above 1. Duplicate records are not detected: they are ordinary
training rows.

**Rules**, in this order, at `fit` and at `predict`:

1. **Invalid → missing.** A value of one of the six `NUMERIC_FEATURES`
   outside its `portfolio.FEATURE_RANGE` (inclusive bounds; ±inf included)
   is treated as missing. Clean data never trigger this rule, also not under
   `covariate_drift` 1, because the transported features stay in their
   ranges. Errors (§13.4) trigger it through the sentinels and through
   densities divided below 1; in-range substitutions and defaults stay
   valid. An extra numeric column (`aux_*`, a user's column) has no range:
   there NaN is missing, and ±inf still raises `ValueError` in the
   regressions (`PoissonGLM`, `PoissonGAM`, `PoissonGLMM`, `GammaGLM`), as
   in v0.3. LightGBM reads such a column as it is, NaN and ±inf included, as
   in v0.3, where it never raised on it.
2. **Imputation values**, learned at `fit` on the training rows the model
   fits (every row; for `GammaGLM` its claiming rows), for every column the
   baseline uses and imputes:
   - numeric (the six features, extra numeric columns): the **lower median**
     of the valid training values, the $\lceil m/2 \rceil$-th smallest of
     the $m$ valid values (unweighted, one per row), so the value is one the
     column takes;
   - schema categorical (`vehicle_brand`, `fuel`, `region`): the
     **exposure-weighted training mode**, the level with the largest
     `math.fsum` of $\min(\tilde e_r, 1)$ over its training rows, the
     smallest code (position in `CATEGORIES`) on ties;
   - a column without any valid training value raises `ValueError` naming
     it.

   They are applied to every missing cell at `fit` and `predict`. Learning
   them changes no output on data without missing cells.
3. **High-cardinality columns** are not imputed. A missing `vehicle_model`
   or `postcode` takes its parent's effect:
   - flat design (`PoissonGLM`, `PoissonGAM` on the sparse engine): the row
     of its block is zero, which is the prediction at the parent's reference
     level, as for an unseen level (§12.10);
   - `PoissonGLMM`: $b = 0$ for the row, so the brand's or the region's
     fixed effect remains;
   - the reference of a parent (D-099) is chosen on the training rows with
     an observed level, with $\min(\tilde e, 1)$ as their exposure.

   The parent itself is imputed by rule 2 when it is missing (`vehicle_brand`
   is in the `vehicle` block of `vehicle_model`; `region`, the parent of
   `postcode`, is an anchor and never missing, §13.6).
4. **Missing indicators** (regressions only: `PoissonGLM`, `PoissonGAM`,
   `PoissonGLMM`'s fixed part, `GammaGLM`):
   - for each column of `X` that the baseline uses and that has at least one
     NaN among the training rows of the data passed to `fit`, in `X` order,
     the 0/1 column $[x_c \text{ is NaN}]$ over the training rows. Invalid
     values (rule 1) are imputed by rule 2 but give no indicator: otherwise
     the sentinels and the densities below 1 would make the indicator of
     `vehicle_age` (of `density`) a strict superset of that of the rest of
     its block, and a superset whose extra rows hold no training claim
     makes the Poisson MLE diverge;
   - columns with identical training vectors are merged (exact equality;
     candidates grouped in a `dict` keyed by `numpy.packbits(v).tobytes()`,
     with no explicit `hash()`, which `tests/test_hygiene.py` forbids, then
     compared with `numpy.array_equal`), keeping the name `missing[<col>]` of
     the first column in `X` order. Errors never write NaN (§13.4) and the
     present columns of a block are NaN together (§13.6), so a block gives
     one indicator at every $\rho$;
   - an indicator is kept only if its training rows hold at least one claim
     ($\sum_r N_r [x_c \text{ is NaN}] \ge 1$; for `GammaGLM`, at least one
     of its fitting rows), which avoids separated columns at small $n$;
   - kept indicators are appended to the end of the fixed design (after the
     extra numeric columns, the splines and the one-hot blocks of v0.3, and
     before the hc blocks of the flat design);
   - at `predict` each kept indicator is $[x_c \text{ is NaN}]$ of its named
     column $c$ in the prediction data (an invalid value gives 0);
   - the fitted coefficient names (`params`, `columns` where a baseline has
     them) include the kept `missing[<col>]` names.
5. **Exposure capped at 1.** Wherever a baseline reads the exposure it uses
   $\min(\tilde e, 1)$: the offset $\log \min(\tilde e, 1)$ of the Poisson
   regressions, the exposure of the level references (rule 3), the weights
   of the modes (rule 2), the `init_score` and weights of LightGBM, and
   `Null`. Clean exposure is at most 1, where the cap is the identity.
6. **Unknown labels still raise.** A categorical value outside its category
   list (schema categoricals), or an hc column whose categories are not the
   catalogue's, raises `ValueError` as in v0.3. `portfolio.category_codes`
   is unchanged and still raises on a missing value; the baselines call it
   only on values without missing cells.
7. **No warnings.** The rules never warn. A dropped indicator is dropped
   silently. The D-045 warnings of the regressions are unchanged.

**Per baseline:**

| Baseline | Numeric features | Schema categoricals | `vehicle_model`, `postcode` | Indicators | Exposure (rule 5) |
| --- | --- | --- | --- | --- | --- |
| `Null` (every target) | not used | not used | not used | — | $\sum N/\sum \min(\tilde e,1)$; pure premium $\sum S/\sum\min(\tilde e,1)$; severity $\sum S/\sum N$ (unchanged) |
| `Oracle` | not used | not used | not used | — | not used: the truth by policy position (§13.8) |
| `PoissonGLM`, statsmodels path (no hc column) | rules 1, 2 | mode | — | yes | offset |
| `PoissonGLM`, sparse engine (hc present) | rules 1, 2 | mode | zero block | yes | offset, level references |
| `PoissonGAM` | rules 1, 2; knots from the valid observed values | mode | zero block | yes | offset, level references |
| `PoissonGLMM` | rules 1, 2 | mode | $b = 0$ | yes (fixed part) | offset |
| `GammaGLM` | rules 1, 2 on its claiming rows | mode on its claiming rows | ignored (v0.3) | yes | mode weights only |
| `LightGBMPoisson`, `LightGBMTweedie` | rule 1, then NaN natively | `_codes_or_nan`, natively | NaN codes (v0.3, §12.10) | none | `init_score`, weights, labels |

- **GAM knots.** The knot rule of §8.6 reads the valid observed training
  values of the variable (missing and invalid cells excluded) and $n$ in
  $\lceil 0.01\,n \rceil$ is their number. Imputed values are then clamped
  like any other value.
- **LightGBM.** No imputation and no indicators: invalid values of the six
  numeric features become NaN (rule 1), numeric NaN is passed through, an
  extra numeric column enters as it is (±inf included, rule 1), and the
  schema categoricals go through the baseline-local
  `_codes_or_nan(name, values)`: float64 codes, the position in `CATEGORIES[name]`, NaN for a missing
  value, `ValueError` for a label outside the list. LightGBM treats both as
  its missing value. `area` keeps its rank, NaN when missing.
  - `LightGBMPoisson`: `init_score` $= \log\min(\tilde e,1) + \log(\sum N /
    \sum \min(\tilde e,1))$.
  - `LightGBMTweedie`: weight $\min(\tilde e,1)$, unit $c = \sum S \sum
    \min(\tilde e,1)/(\sum N)^2$, label $S/(\min(\tilde e,1)\,c)$,
    `init_score` $2\log(\sum N/\sum\min(\tilde e,1))$ (§10.8 with the capped
    exposure).
- **Fitted state** is private (`_imputed`: column → value; `_missing_columns`:
  the kept indicators with their merged columns). No public attribute,
  parameter or warning is added.
- **`coefficient_recovery`** refuses a task with any defect knob > 0, after
  the refusals of v0.3, with a `ValueError` that names the positive knobs
  (in knob order): the observed design is not the design of the true
  coefficients.

**Contracts that change** (a behaviour change, listed in the stage report;
no threshold is relaxed):

- §8.6: the offset of the Poisson regressions and the `init_score` of
  `LightGBMPoisson` use $\min(e, 1)$; the GAM knot rule reads the valid
  observed training values; a missing value no longer raises.
- §10.8: `GammaGLM` imputes on its claiming rows; `LightGBMTweedie` and
  `Null(target="pure_premium")` use $\min(e, 1)$.
- §12.10: "A missing value raises `ValueError` at fit and predict, as for the
  brand" is replaced by rule 3. The category-list checks stay.
- `insbench.baselines._base`: `numeric_values` accepts NaN in the columns the
  rules impute; `training_arrays` returns the capped exposure.
- The tests that pin `ValueError` on NaN (in `tests/test_baselines.py`,
  `tests/test_baselines_hc.py`, `tests/test_glmm.py` and
  `tests/test_baselines_severity.py`) are rewritten.

### 13.10 Level 4

Decisions: D-139 (the preset; tuned values: D-139), D-140 (the tuning rule),
D-138 (the value of `exposure_error_rate`), D-132 (owner: freMTPL2
aggregates as sources; every other new constant is provisional), D-128
(owner: no cancellations). Level 4 is level 3 plus a heavy severity tail,
moderate drift and data defects. All values below are *(prov.)* (D-132,
extending D-091); the tuning rule only raises `missing_rate` and
`error_rate`. The presets of levels 0–3 are unchanged, with the five v0.4
knobs at their defaults.

| Knob | Level 3 | Level 4 *(prov.; tuned values: D-139)* | Note |
| --- | --- | --- | --- |
| frequency, portfolio and hc knobs (`target_freq` … `postcode_weight`) | §12.7 | same | `weights` 0.3/0.3/0.4, 3 interactions, `step_share` 0.3, φ 0.3, 10 noise features, 400 models, 2000 postcodes, both weights 0.15, `full_year_share` 0.25 |
| `target_sev`, `sev_signal_strength`, `severity_family`, `freq_sev_dependence` | 2000, 0.3, gamma, 0 | same | |
| `tail_prob` | 0.0 | 0.05 | the setting of the v0.2 acceptance (§10.10) |
| `tail_alpha` | 2.5 | 2.5 | finite variance; α ≤ 2 makes severity Scores unstable (§11) |
| `covariate_drift` | 0 | 0.5 | half the stress setting F of §12.12 |
| `concept_drift` | 0 | 0.25 | level trend $\kappa\zeta = -0.03$ per year ($\kappa = -0.12$, D-125) |
| `inflation` | 0 | 0.03 | 3 % a year |
| `missing_rate` | 0 | 0.10 | tuned (D-139, D-140): candidate 7, at the cap 0.10; the start of the tuning was 0.03 |
| `missing_mechanism` | "MCAR" | "MNAR" | missingness that depends on the block's own clean value (§13.6) |
| `error_rate` | 0 | 0.045 | per eligible cell; tuned (D-139, D-140): candidate 7; the start of the tuning was 0.01 |
| `duplicate_rate` | 0 | 0.01 | below the freMTPL2 bound 0.0137 for zero-claim copies (D-132) |
| `exposure_error_rate` | 0 | 0.0124 | expected share of recorded exposure above 1 equal to freMTPL2's 0.181 % (§13.5, D-138) |

**Texts** (`list_levels`, `LEVELS[4]`): `name` `real_life` (unchanged),
`since` "0.4", `available` true.

- `description`: "As in real life: level 3 plus a heavy severity tail,
  moderate drift and data defects (missing values, input errors, duplicates,
  exposure artefacts)."
- `structure`: "real life: level 3's interactions, vehicle models and
  postcodes, moderate covariate and concept drift, claims inflation and a
  Pareto severity tail; the observed data carry defects while the truth and
  the evaluation stay clean".

**What level 4 certifies.** No single structure: every structure of levels
1–3 and of the v0.3 time axis is present at once (L4.3, §13.12). Robustness:
every baseline fits and predicts on the observed data (L4.1), the evaluation
is that of the clean truth (A3), and the defects cost the models that read
`X` (L4.2). Which baseline wins is a result, not a criterion (D-057).

Expected sizes (design probes on tuning worlds 0–4, `seed` 0; not acceptance
worlds): with the drift values of the table the frozen-time oracle loses
0.015–0.017 of the Score out of time; with 3 % block missingness (MCAR,
anchors observed) the drops Score(clean) − Score(observed) were about
0.012–0.020 for `LightGBMPoisson` and `PoissonGLM` without hc columns,
0.017–0.043 for `GammaGLM` (about 4 sd of the corruption noise), and
0.037–0.059 for `LightGBMTweedie` in probes that also made the anchors
missing, while the drops of the flat `PoissonGLM` and `PoissonGAM` were
$0 \pm 0.015$ (hence their exclusion from L4.2).

**Tuning rule** (D-140; fixed before any run). Tuning worlds `dgp_seed`
0–99, `seed` 0 (D-023), except the noise estimate of step 2 (`dgp_seed` 0,
`seed` 1–20, the D-107 reading of D-090). Fixed a priori: level 3's knobs,
the tail, the drift values, `missing_mechanism` "MNAR", `duplicate_rate`
0.01 and `exposure_error_rate` 0.0124. Tuned, only ever raised: `missing_rate`
and `error_rate`, through the candidates $j = 0, 1, \dots, 8$, tried in this
order:

$$
\texttt{missing\_rate}_j = \min(0.03 + 0.01j,\ 0.10), \qquad
\texttt{error\_rate}_j = \min(0.01 + 0.005j,\ 0.05),
$$

that is, the decimal literals 0.03, 0.04, …, 0.10, 0.10 and 0.010, 0.015,
…, 0.050 (`round(0.03 + 0.01 * j, 2)` and `round(0.01 + 0.005 * j, 3)`
before the minimum; in float64, $0.01 + 0.005 \times 7$ is not 0.045). The
steps 0.01 and 0.005 and the caps 0.10 and 0.05 are *(prov.)*.

1. **Screen** candidate $j$ on all 100 worlds, deterministic (200 000
   policies, `split("random", 0.2)`, no fit beyond `Null`). It passes if, in
   every world:
   - L4.3 (a)–(d) of §13.12 hold;
   - each realised defect share lies within ±20 % *(prov.)* (relative) of
     its expectation: `achieved["observed"]["missing"]["cell_share"]`
     (§13.11) against `missing_rate`; `sum(selected_cells.values())` over
     $n$ times the number of eligible columns of §13.4, against
     `error_rate`; `n_copies`/$n$ against `duplicate_rate`;
     `selected_artefacts`/$n$ against `exposure_error_rate`
     (`selected_cells` and `selected_artefacts` from `Observed.statistics`,
     §13.3, which the tuning code reads from the task; no-ops included).
2. **Confirm** candidate $j$ on worlds 0–19 (`seed` 0, 200 000 policies,
   `split("random", 0.2)`).
   - For each L4.2 model $m$ (§13.12) and world $w$: the drop $\Delta
     S_{m,w} = \text{Score}_\text{clean} - \text{Score}_\text{obs}$, with
     the definitions of L4.2.
   - $\operatorname{sd}_m$ is the sample sd (ddof 1) of the drop $\Delta
     S_m$ over `dgp_seed` 0 with `seed` 1–20 (20 values, recomputed per
     candidate).
   - Confirmed iff $\Delta S_{m,w} \ge 4\operatorname{sd}_m$ *(prov.; the
     D-107 rule)* for every model
     in every one of the 20 worlds, and L4.1 holds in all of them.

   With 19 degrees of freedom the true sd is at most 1.37 times the estimate
   with 95 % probability (§12.12). So if a model's expected drop in a world
   is at least 4 estimated sds, it is at least 2.92 true sds,
   $\Pr(\text{drop} > 0) \ge 0.998$ per world, and the model passes "≥ 18 of
   20" with probability 0.99999; jointly for the six models 0.99996. (The
   2-sd rule of the level-4 design gave 0.52–0.94 jointly.)
3. **Otherwise** take the next candidate, from step 1. The rates are never
   lowered. If candidate 8 (0.10, 0.05) fails, the owner is asked; the
   criterion is never relaxed (invariant 9).
4. **Record** in D-139 and D-140: the chosen rates, the screen minima per
   criterion over the 100 worlds, $\operatorname{sd}_m$, the smallest
   $\Delta S_{m,w}/\operatorname{sd}_m$ per model, the warnings and the
   runtime; update the table above and `_LEVEL_4_KNOBS` (`insbench/config.py`).

The confirmation fits about 480 models per candidate (6 models × 2 data
versions × 20 worlds, and the same for the 20 noise seeds), plus the L4.1
fits. It runs as a resumable background job (one JSON line per world, model
and data version, as `benchmarks/score_table.py`).

**Tuning result** (D-139, D-140; tuning worlds only, run of 2026-12-16 with
`benchmarks/level4_tuning.py`). Candidate 7 (`missing_rate` 0.10,
`error_rate` 0.045) is the first confirmed; it is the preset.

1. **Screen.** Every candidate 0–7 passes in 100 of 100 worlds. The minima
   of L4.3 do not depend on the rates: (a) 0.1640 (`dgp_seed` 11), (b)
   0.2524 (`dgp_seed` 74), (c) 0.0086 (`dgp_seed` 83), (d) on in every
   world. The realised defect shares of candidate 7 are 0.09885 (missing,
   −1.2 %), 0.04494 (errors, −0.1 %), 0.00987 (duplicates, −1.3 %) and
   0.01281 (exposure artefacts, +3.3 %). They are the same in every world:
   the clean portfolio and the defect draws depend on `seed` only, so with
   `seed` 0 the ±20 % check is one draw per candidate.
2. **Confirmation.** The smallest $\Delta S_{m,w}/\operatorname{sd}_m$ over
   worlds 0–19, with the number of worlds at or above 4 (`sd_m` in
   brackets):

   | j | `missing_rate`, `error_rate` | `LightGBMPoisson` | `PoissonGLMM` | `PoissonGLM` without hc | `PoissonGAM` without hc | `GammaGLM` | `LightGBMTweedie` | Verdict |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | 0 | 0.03, 0.01 | 4.94, 20 (0.0041) | 11.92, 20 (0.0025) | 11.34, 20 (0.0021) | 4.79, 20 (0.0026) | 2.27, 11 (0.0081) | 3.06, 16 (0.0095) | not confirmed |
   | 1 | 0.04, 0.015 | 4.34, 20 (0.0064) | 16.22, 20 (0.0026) | 14.69, 20 (0.0023) | 7.29, 20 (0.0024) | 2.60, 6 (0.0105) | 3.72, 17 (0.0103) | not confirmed |
   | 2 | 0.05, 0.02 | 6.12, 20 (0.0054) | 18.34, 20 (0.0027) | 17.26, 20 (0.0024) | 5.76, 20 (0.0034) | 3.21, 16 (0.0099) | 5.74, 20 (0.0083) | not confirmed |
   | 3 | 0.06, 0.025 | 6.99, 20 (0.0054) | 20.37, 20 (0.0030) | 17.98, 20 (0.0028) | 7.19, 20 (0.0033) | 3.15, 17 (0.0105) | 4.93, 20 (0.0107) | not confirmed |
   | 4 | 0.07, 0.03 | 7.41, 20 (0.0058) | 21.73, 20 (0.0032) | 20.00, 20 (0.0029) | 9.70, 20 (0.0029) | 3.71, 18 (0.0113) | 6.34, 20 (0.0094) | not confirmed |
   | 5 | 0.08, 0.035 | 7.66, 20 (0.0061) | 21.58, 20 (0.0036) | 21.92, 20 (0.0030) | 10.49, 20 (0.0030) | 3.89, 18 (0.0131) | 6.00, 20 (0.0103) | not confirmed |
   | 6 | 0.09, 0.04 | 8.74, 20 (0.0063) | 21.99, 20 (0.0040) | 21.48, 20 (0.0034) | 10.98, 20 (0.0033) | 3.97, 19 (0.0126) | 6.33, 20 (0.0108) | not confirmed |
   | 7 | 0.10, 0.045 | 7.25, 20 (0.0082) | 24.57, 20 (0.0039) | 24.45, 20 (0.0033) | 10.32, 20 (0.0036) | 4.02, 20 (0.0142) | 7.37, 20 (0.0100) | confirmed |

   `GammaGLM` (severity) decides the rule: its drop and its noise sd grow
   together with the rates, and candidate 7 passes with 4.02 in its worst
   world (`dgp_seed` 14). Every drop of every candidate is positive in 20 of
   20 worlds. L4.1 holds in 20 of 20 worlds for every candidate, with no
   warning other than the expected D-045 warnings of the flat `PoissonGLM`
   and `PoissonGAM` (40 each per candidate).
3. **Size of the defects at the preset** (`dgp_seed` 0, `seed` 0, 200 000
   policies): 9.9 % of the eligible cells and 40.5 % of the records have a
   missing value; 1 974 copies (0.99 % of the records); 998 `full_term` and
   1 231 `overlap` artefacts.
4. **Runtime.** On one 10-core laptop, from 21:49 to 23:53 (2 h 4 min) for
   candidates 0–7: a screen takes about 1 min with 4 processes, a
   confirmation 10–16 min with 2 processes (17 min for candidate 0, which
   also fits the twins that every candidate shares). The largest peak RSS of
   a process is 5.4 GB.

### 13.11 Card (schema 4), command line and golden snapshots

Decisions: D-126 (owner: `Card.corruption`, card schema 4,
`policies_clean`), D-133 (schema 4), D-142 (card, command line, `truth`),
D-143 (goldens), D-060, D-077.

**Card.** `card.SCHEMA_VERSION` becomes 4.

- Cards of schema 1–3 are refused with the message that says how to
  regenerate them (D-060). `_OLD_LAYOUTS` gains `3`: "the layout of insbench
  0.3 (24 knobs, no data-quality knobs, no `corruption`)".
- Everything else of §6.1, §10.6 and §12.11 holds. In particular
  `make_task(card.level, n_policies=card.n_policies, dgp_seed=card.dgp_seed,
  seed=card.seed, overrides=card.knobs)` regenerates the task, its observed
  data included (they are sample-side), and `World.from_dict(card.world)` is
  unchanged.
- **`knobs`**: the 29 knobs of `KNOB_NAMES` (§13.1).
- **`feature_dag`**: unchanged. It describes the clean DAG (int64 dtypes,
  clean definitions).
- **`world`**: unchanged in keys; `world["knobs"]` holds the 29 knobs
  (equal to `knobs`, checked by `__post_init__` as in v0.3). Nothing else in
  `world` depends on an observation knob; the observation model is not part
  of the world.
- **`corruption`** (new field `Card.corruption: dict | None = None`,
  keyword-only, the last field of the dataclass, after `disclaimer`).
  `to_dict` and `to_json` place the key `corruption` after `world`;
  `from_dict` takes the keys by name. It is `None` iff every defect knob is
  0 (`__post_init__` checks this against `knobs`: "the card is inconsistent:
  ..."). Otherwise a mapping of plain JSON values, keys in this order, each
  sub-block `None` when its knob is 0:
  - `order`: `["errors", "exposure", "missing", "duplicates"]` (§13.3);
  - `errors`: `rate`, `unit` ("eligible cell"), `columns` (the present
    eligible columns of §13.4 in `X` order), `forms` (column → list of the
    form names of §13.4 in form order), `shares` ("equal"), `defaults`
    (`bonus_malus` 100, `vehicle_age` 0), `sentinels` (`driver_age` 99,
    `vehicle_age` 99), `density_divisor` (the float 100.0 that the code
    divides by, `100.0` in the JSON), `definition` (the substitution
    and wrong-level rules of §13.4 as text), `streams`
    (`corruption/errors/<column>` per column);
  - `exposure`: `rate`, `forms` (`["full_term", "overlap"]`), `shares`
    ("equal"), `definition` ("full_term: recorded days 365; overlap: recorded
    days D + O, O = 1 + min(82, floor(83 w))"), `stream`
    (`corruption/exposure`);
  - `missing`: `rate`, `mechanism`, `always_observed` (`["driver_age",
    "region"]`), `blocks` (per present block: `name`, `columns`, `stream`,
    `mnar_driver`, `mnar_direction`), `mar_terms`, `mnar_weight`
    ($\kappa_\text{M}$), `dtypes` (column → dtype name, for every eligible
    column of §13.6: `"float64"` for the numeric ones, `"category"` for the
    categoricals, whose categories are in `feature_dag`), `definition`; the
    constants are those of §13.6. `dtypes` is the schema to pass to
    `pandas.read_csv`;
  - `duplicates`: `rate`, `copies_max` 1, `id_offset` 1000000000,
    `placement` ("right after the original record"), `claims` ("none:
    claim_count 0"), `stream` (`corruption/duplicates`);
  - `evaluation`: "truth, evaluation and ceilings use the clean data; test
    parts hold original records only".
- **`calibration`**: `targets` unchanged. Every existing key of `achieved`
  stays a statistic of the clean portfolio ($n$ policies, clean $e$, $N$ and
  $X$), so it is unchanged at every defect knob. `achieved` gains a last key
  `observed`: `None` without defects, otherwise, in this order:
  - `n_rows` ($n_\text{rec}$) and `n_copies` ($n_\text{copy}$);
  - `missing` (`None` at `missing_rate` 0): `cell_share` (missing eligible
    cells over eligible cells of the $n$ originals, §13.6), `row_share`
    (originals with at least one missing cell), `by_column` (column →
    missing share, eligible columns in `X` order);
  - `errors` (`None` at `error_rate` 0): `changed_cells` ({column: {form:
    count}}, the cells of the originals whose final observed value is not
    missing and differs from the clean value, by the form of §13.4 that
    changed them; a no-op default or sentinel, and a changed cell that is
    later missing, do not count), `out_of_range` (for the six
    `NUMERIC_FEATURES`: column → originals whose observed value lies outside
    `FEATURE_RANGE`), `inconsistent` (`licence_above_age`: `licence_years` >
    `driver_age` − 18; `area_vs_density`: `area` is not the area of the
    observed `density`; `model_outside_brand`; `postcode_outside_region`;
    the last two `None` without their column; §13.4), counted on the
    observed originals, where a missing cell is neither out of range nor
    inconsistent;
  - `exposure` (`None` at `exposure_error_rate` 0): `full_term` and
    `overlap` (originals whose recorded days differ from $D$, by form; a
    `full_term` artefact on a 365-day policy changes nothing and is not
    counted), `recorded_total_exposure` ($\sum_r \tilde e_r$ over the
    $n_\text{rec}$ records, copies included, `math.fsum`);
  - `recorded_frequency`: $\sum_r \texttt{claim\_count}_r / \sum_r \tilde
    e_r$ over the records, what a naive analysis of `policies.<ext>` finds,
    next to the clean `observed_frequency`.
- `Card.__str__` prints `observed` as one indented line per key, the
  nested mappings on one line, and one line per non-`None` sub-block of
  `corruption` with its rate. Without defects it prints `observed = n/a`
  (the existing rendering of `None`) and no `corruption` section.
- Size: at the level-4 preset `corruption` and `observed` add a few kB (an
  estimate, not measured).

**Command line** (§10.9, §12.11, extended).

- `insbench generate` on a defect task writes:
  - `policies.<ext>` = `task.data.to_frame()`: the $n_\text{rec}$ records
    (observed `X`, recorded `exposure`, the record's `claim_count`,
    `start_date`);
  - `claims.<ext>` = `task.data.claims`: the claims of the originals, each
    once (the v0.3 table, bit for bit);
  - `truth.<ext>` = `task.truth(task.data)`: one row per record, copies
    with their own id (the unchanged code path);
  - `policies_clean.<ext>` = `task.clean_data(task.data).to_frame()`: the
    $n$ clean policies, byte-identical to the `policies.<ext>` that the task
    with the defect knobs at 0 writes in the same format. Written only when a
    defect knob is positive;
  - `card.json` and, when `n_postcodes` > 0, `postcodes.<ext>`, as in v0.3.
- There is no `defects.<ext>`: the defects follow from comparing the two
  policies tables by `policy_id` (a copy compares with the clean row of
  `policy_id − 1000000000`).
- `TABLES` becomes `("policies", "claims", "truth", "policies_clean")`.
  The stale-file logic covers the new name: after a run without defects, the
  warning on stderr also names a `policies_clean.<ext>` left in DIR, which
  is never deleted. The rules on overwriting and failed runs of §10.9 hold
  for it.
- The summary line counts the rows of `policies.<ext>` ($n_\text{rec}$) and
  the claims.
- **CSV.** When `missing_rate` > 0, the four integer columns made float64
  by §13.6 hold only integers and NaN; they are written as integers, with an
  empty field for NaN (through pandas' nullable `Int64` at write time).
  Categorical NaN is an empty field. No other column is affected, so CSV
  files of tasks without missing values are byte-identical to v0.3's (a
  general rule over every integer-valued float64 column would change, for
  example, an all-1.0 `exposure` column). A column read back with
  `pandas.read_csv` has the dtype the data imply; the card's
  `corruption["missing"]["dtypes"]` is the schema to pass (no round-trip
  promise without it).
- **Parquet** writes the in-memory dtypes (float64; NaN becomes a null, as
  pyarrow writes it).
- `--set` takes the five new knobs (`--set missing_rate=0.05
  missing_mechanism=MAR`; a non-JSON value stays a string). `--level 4`
  works.
- `insbench levels` prints the five new knob lines per level, and level 4 as
  available (the `list_levels()` columns of §13.1).

**Golden snapshots** (D-077: additions only). Every existing file stays
byte-identical, `rng_raw_streams.json` included: v0.4 adds no root (the root
`corruption` is already registered). `--update-golden` runs only on the new
node ids, for example `pytest tests/golden/test_golden_corruption.py
--update-golden`, then `git diff --stat tests/golden/data` must list only
the new files; record them in the CHANGELOG.

The mechanism files do not depend on `dgp_seed` (§13.3), so they use one
world: `dgp_seed` 0, `seed` 0, 5 000 policies, in the new module
`tests/golden/test_golden_corruption.py`.

| File | Task | Content |
| --- | --- | --- |
| `missing_l3_mcar.json`, `missing_l3_mar.json`, `missing_l3_mnar.json` | level-3 preset, `missing_rate` 0.2, the mechanism | the positions of the missing cells per eligible column of §13.6 (exact), `achieved["observed"]["missing"]` |
| `errors_l3.json` | level-3 preset, `error_rate` 0.3 | per eligible column of §13.4 the positions and observed values of the changed cells (integers and labels exact, `density` as floats), `achieved["observed"]["errors"]` |
| `duplicates_l2.json` | level-2 preset, `duplicate_rate` 0.3, `error_rate` 0.05, `missing_rate` 0.1 | `policy_id` of `task.data`, both parts of `split("random")` as record ids (exact); copies equal to their originals is asserted, not stored |
| `exposure_l2.json` | level-2 preset, `exposure_error_rate` 0.3 | positions, form and recorded days of the changed policies (exact), `achieved["observed"]["exposure"]` |
| `world_l4_d{0,1,2}.json` | level-4 preset, 5 000 policies, `seed` 0 | as `world_l3`: every column of the clean `X` (`task.clean_data(task.data)`), λ, both parts of `split("random")` as record ids |
| `severity_l4_d{0,1,2}.json` | the same | as `severity_l3`: `mu_true`, `pp_true`, the claims table with `claim_date` as int64 day offsets |
| `corruption_l4_d{0,1,2}.json` | the same | the observed `X` of `task.data` (NaN as null), the recorded days, `policy_id`, `achieved["observed"]` |

The level-4 files are written after the tuning (D-139, D-140), through
separate `LEVELS_V04 = (4,)` tuples in `test_golden_worlds.py` and
`test_golden_severity.py` and in `test_golden_corruption.py`, like the
level-3 files (§12.11). Level-4 files written: `world_l4_d{0,1,2}.json`, `severity_l4_d{0,1,2}.json` and `corruption_l4_d{0,1,2}.json` (D-153).

### 13.12 Acceptance protocol for v0.4

Decisions: D-129 (owner), D-090 (the pattern of fresh worlds), D-107 (the
noise protocol), D-140, D-143. The v0.4 criteria are new, and the defect
mechanisms were designed by agents that probed tuning worlds, so they are
checked on fresh worlds.

- **Data:**
  - `make_task(4, n_policies=200_000, dgp_seed=d, seed=d)`;
  - `split("random", test_size=0.2)`, and for L4.1, A3 and L4.3 (c) also
    `split("out_of_time", test_size=0.2)`;
  - Scores on the test part of 40 000 policies.
  - The **twin** of a task is the same `make_task` call with every defect
    knob at 0: `overrides={"missing_rate": 0.0, "error_rate": 0.0,
    "duplicate_rate": 0.0, "exposure_error_rate": 0.0}`
    (`missing_mechanism` keeps "MNAR", which does nothing at rate 0). It has
    the identical clean truth, claims and test parts (A2), so a comparison
    with the twin isolates the defects.
- **Worlds** (D-129, owner): `dgp_seed` 3000–3019 with `seed` = `dgp_seed`.
  - The criteria of v0.1 and v0.2 stay on 1000–1019 and those of v0.3 on
    2000–2019. They must still hold, and their suites are re-run (their data
    and baselines are bit-identical, A1).
  - The level-4 preset is tuned on `dgp_seed` 0–99 with `seed` 0, and the
    noise estimate uses `dgp_seed` 0 with `seed` 1–20 (§13.10).
  - The benchmark tools refuse `dgp_seed` and `seed` in 3000–3019 outside
    protocol mode (the D-090 implementation, extended in
    `benchmarks/score_table.py` and `learning_curves.py`). There the
    protocol is level 4 with `seed` = `dgp_seed`, no overrides (refused,
    not warned as on 1000–1019 and 2000–2019), every model and target
    (`score_table.py`) or sizes among the defaults (`learning_curves.py`);
    anything else exits with status 2, and the sample seeds 3000–3019 are
    refused on every other world. `drift_table.py` and `realism.py`, which have no
    v0.4 protocol, refuse these worlds entirely and their sample seeds on
    other worlds; `benchmarks/level4_tuning.py` accepts `dgp_seed` and
    `seed` in 0–99 only.

**A1. Corruption off = v0.3, bit for bit** (fast suite).

- Every golden file is byte-identical, `rng_raw_streams.json` included.
- A stream spy: with every defect knob at 0, `make_task` creates no
  `corruption/*` stream, at every level 0–3 and with the v0.3 overrides of
  the property test.
- Property test (hypothesis, $n \le 2\,000$): for any valid overrides with
  the defect knobs at 0 and any `missing_mechanism`: no NaN in `X`, exposure
  in $(0, 1]$, counts ≥ 0, λ and `mu_true` > 0 (the overview's "no NaN with
  corruption switched off"); `task.clean_data(task.data) == task.data`;
  `card.corruption` and `achieved["observed"]` are `None`.
- At levels 0–3 every data output (`task.data`, both parts of both splits,
  the claims, `truth`, `ceilings` of the test part) of the preset equals
  that of the preset with the four rates set explicitly to 0 and
  `missing_mechanism` "MNAR". The cards differ only in
  `knobs["missing_mechanism"]` and its copy in `world["knobs"]`.
- The baselines give their v0.3 predictions on levels 0–3 fixtures, bit for
  bit (§13.9), and the acceptance suites of §9, §10.10 and §12.12 pass
  again.

**Fast-suite tests of the defects** (D-143; every PR), in addition to A1,
the checks of §13.3, the tests named in §13.1, §13.5, §13.6 and §13.8, and
the goldens of §13.11:

- *Property test with the defect knobs on* (`tests/test_properties.py`,
  hypothesis, $n \le 2\,000$): any level 0–4, any valid overrides of the
  v0.3 property test, the four rates drawn from their ranges and any
  mechanism. Asserted:
  - `Dataset` accepts `task.data` and every part of both splits;
  - `len(task.data)` $= n + \sum_i B_i$; the original ids are $1..n$ in
    order, and each copy id $10^9 + i$ comes right after id $i$, with
    `claim_count` 0, no claim rows, and `X` (NaN in the same cells),
    exposure and `start_date` equal to its original's;
  - NaN only in the eligible columns of §13.6, never in `driver_age`,
    `region` or outside `X`; the present columns of a block are NaN
    together; dtypes as in §13.6, a function of the knobs only; every
    non-missing observed value in the table of §13.4;
  - recorded exposure in $(0, 448/365]$ and at least the clean exposure of
    the record's policy; clean exposure (`clean_data`) in $(0, 1]$; counts
    ≥ 0; λ and `mu_true` > 0;
  - `task.clean_data(task.data)` equals the twin's `task.data` (§13.8);
    the test parts of both splits have the twin's `policy_id` arrays, and no
    record of a test policy (id $i$ or $10^9 + i$) is in a training part;
  - the truth (`truth(on)`, as `Oracle` predicts it) has Excess exactly 0
    on every part of both splits, copies included;
  - `card.corruption` and `achieved["observed"]` are `None` iff the four
    rates are 0, and the card's JSON is strict (no NaN or Infinity).
- *Prefix stability and nesting, per defect* (each defect alone, and all
  four on): the records of a task with $m$ policies are the first records
  of the same task with $n > m$ (ids, values, dtypes); at rate₁ < rate₂,
  the other knobs fixed, the selected error cells, the artefacts, the masks
  (per mechanism) and the copies are subsets, with the same values (§13.2).
- *Forms* (hand-built inputs): schema, bounds and no-ops of each form of
  §13.4 and §13.5. Substitution exhaustively over the five ranges and the
  nine $j$ (in range, never $v$, $|v' - v| \le 9$, nine distinct values);
  a default or sentinel no-op is in `selected_cells` but not in
  `changed_cells`; `unit` gives values in $[0.01, 300]$; a wrong level keeps
  the categories and the `ordered` flag and is never a no-op; the form index
  $\min(K - 1, \lfloor K u \rfloor)$ gives each of $K$ forms on a share $1/K$
  of a fine grid of $u$, and $u = 1 - 2^{-53}$ gives form $K - 1$; `overlap`
  reaches each $O \in 1..83$ and nothing else; `full_term` is a no-op at
  $D = 365$.
- *Masks*: anchors never missing; MNAR $\pi$ non-decreasing in its driver
  for $\sigma_b = +1$ and non-increasing for $\sigma_b = -1$; MAR $\pi$ a
  function of $(A, \text{region}, k)$ only.
- *Rates* (level-3 preset, so $\xi = 0$; 200 000 policies, `dgp_seed` 0,
  `seed` 0): for each mechanism and `dependence_strength` $d \in \{0, 0.5,
  1\}$, at $p = 0.1$, the missing share of every eligible column lies
  within $4\sqrt{p(1 - p)/n}$ of $p$ (at $\xi = 0$ each cell is exactly
  Bernoulli($p$), §13.6); at $\rho = \delta = \varepsilon = 0.1$,
  `selected_cells[c]`/$n$ for every eligible column, `n_copies`/$n$ and
  `selected_artefacts`/$n$ lie within $4\sqrt{0.1 \times 0.9/n}$ of 0.1.
- *Grouped split*: on a task with $\delta > 0$, the test ids of both split
  kinds equal the twin's, no copy id is in a test part, and each copy
  follows its original in the training part.

**A2. Defects change only the observed data** (slow; 200 000 policies,
`dgp_seed` = `seed` = 3000). Settings, each compared with its twin:

| Setting | Changes (asserted, so the check is not vacuous) |
| --- | --- |
| level 3, `missing_rate` 0.1, each of MCAR, MAR, MNAR | NaN cells in every present block |
| level 3, `error_rate` 0.05 | changed cells in every eligible column of §13.4 |
| level 3, `duplicate_rate` 0.05 | copy records |
| level 3, `exposure_error_rate` 0.05 | recorded days ≠ $D$ under both forms |
| level 4 preset | all of the above |

In each setting these are bit-identical to the twin's: λ, `mu_true` and
`pp_true` by policy (`task.truth(task.clean_data(task.data))`), the claim
counts of the originals, the claims (amounts, claim dates), the start
dates, `task.clean_data(task.data)`, the **distinct policies** of both
parts of both splits (each record's policy, repeats removed, in order of
first appearance; the test parts then have identical `policy_id` arrays,
while a training part also holds copy ids), the ceilings of the random test
part, the card's `feature_dag`, and the card's `world` without its `knobs`
entry (`world["knobs"]` is a copy of `card.knobs` and differs by the defect
knobs; every other key of `world` is identical). The structural oracle-safety
test of §13.3 runs in the fast suite.

**A3. Metrics always use the clean truth** (slow; level 4, every world
3000–3019, both splits).

- `Oracle` scores exactly 1.0 for frequency, severity and pure premium on
  both observed parts (prediction = truth bit for bit, Excess exactly 0,
  §8.1), copies included.
- For the prediction `pred` of every L4.1 fit: `evaluate(pred, on=test)`
  equals `evaluate(pred, on=task.clean_data(test))` field by field, bit for
  bit, and likewise `evaluate_severity` and `evaluate_pure_premium`.
- `report.excess` equals $\sum 2e\,h(\lambda, \hat\lambda)/\sum e$ (§8.1)
  recomputed from `task.truth(test)` and `task.clean_data(test).exposure`
  (rtol $10^{-12}$).

**L4.1. Baselines run on real-life data.** In every world and both splits,
each of `Null` (three targets), `PoissonGLM()`, `PoissonGAM()` (both flat,
since `X` has hc columns), `LightGBMPoisson()`, `PoissonGLMM()`,
`GammaGLM()` and `LightGBMTweedie()` fits on the observed training part and
predicts the observed test part without an exception, and every prediction
is finite and > 0. Warnings are recorded and printed with the table. The
D-045 warnings of the flat `PoissonGLM` and `PoissonGAM` are expected; no
warning may come from the defect rules (D-141). A warning cannot be traced
to the defect rules (the baselines warn at the caller's level), so
`tests/test_acceptance_v04.py` fails on any other warning, as at level 3
(§12.12); `benchmarks/score_table.py` and `benchmarks/level4_tuning.py`
fail L4.1 only on an exception or a prediction that is not finite and > 0,
and list every other warning for review.

**L4.2. Defects bite** (random split). For each model below,
$\text{Score}_\text{obs} < \text{Score}_\text{clean}$ (strict) in at least
18 of the 20 worlds, where $\text{Score}_\text{obs}$ is the Score of the
model fitted on the observed training part and scored on the observed test
part, and $\text{Score}_\text{clean}$ that of the same model fitted on the
twin's training part and scored on the twin's test part:

1. `LightGBMPoisson()`, frequency (`evaluate`);
2. `PoissonGLMM()` (`spatial=True`), frequency;
3. `PoissonGLM()` fitted and scored without the columns `vehicle_model` and
   `postcode` (dropped from `X` before `fit` and `predict`, as in L3.2; the
   statsmodels path), frequency;
4. `PoissonGAM()` without the same two columns, frequency;
5. `GammaGLM()`, severity (`evaluate_severity`);
6. `LightGBMTweedie()` (power 1.5), pure premium (`evaluate_pure_premium` at
   its default power 1.5).

The flat `PoissonGLM()` and `PoissonGAM()` are fitted both ways and
reported, without a criterion: near a Score of 0 their drop is noise of
either sign. `Null` and `Oracle` are excluded (their predictions do not read
`X`).

**L4.3. No single structure.** In every world:

- (a) `shares["vehicle_model"] + shares["postcode"] ≥ 0.08`, the exact
  shares of $\operatorname{Var}_R(\log\lambda)$ from
  `card.world["reference"]["shares"]` (as L3.3);
- (b) `1 − task.ceilings(test).additive ≥ 0.08` on the test part of
  `split("random", 0.2)`, with the ceilings on the clean features and the
  clean exposure (§13.8; the level-2 criterion of §9);
- (c) the frozen-time oracle (proxy (ii) of §12.12) loses out of time. For
  each split kind $s$ (`"random"`, `"out_of_time"`, `test_size` 0.2):
  - $\bar\tau_s$ = the unweighted mean of $k_i/365$ over the distinct
    policies of the training part (`task.clean_data(train)`: copies do not
    count);
  - the frozen-time prediction of each test policy is
    `World.lambda_period(x_i, τ̄_s, e_i)` $= \exp(a_i + b_i\bar\tau_s)\,
    \phi(b_i e_i)$, with the clean features $x_i$ and the clean exposure
    $e_i$ (`task.clean_data(test)`; §12.8 defines $a$, $b$, $\phi$);
  - $S_s$ = `task.evaluate(prediction, on=test).score`;
  - criterion: $S_\text{random} - S_\text{out\_of\_time} > 0$. Direction
    only: the screen threshold 0.02 of §12.12 belongs to the stress
    settings of the drift tuning, not to level 4.
- (d) the tail is on: `card.world["severity"]["tail_threshold"]` is not
  `None`.

**Frequency sanity check.** On 1 000 000 policies at level 4 (`dgp_seed`
3000, `seed` 3000), $\sum N/\sum e$ over the $n$ policies (clean counts and
clean exposure, `task.clean_data(task.data)`) is within ±2 % of $\sum
e\lambda/\sum e$ (λ = `lambda_true`, the period truth). Not `target_freq`:
under concept drift `target_freq` holds at $\tau = 0$ on $R$ only. The
relative sd is about 0.45 %, so the band is about 4.4 sd. This checks the
claim draw against the period truth, not the calibration of β₀ (§11).

**Reported results (not criteria).**

- Per world and model (`benchmarks/score_table.py` at level 4, worlds
  3000–3019, protocol mode): three Scores, clean→clean, observed→observed
  and observed→clean (fitted on the observed training part, predicting
  `task.clean_data(test)`). The last splits the damage:
  $\text{Score}_\text{clean} - \text{Score}_\text{obs} =
  [\text{clean}{\to}\text{clean} - \text{obs}{\to}\text{clean}] +
  [\text{obs}{\to}\text{clean} - \text{obs}{\to}\text{obs}]$, training-side
  plus prediction-side.
- The flat `PoissonGLM` and `PoissonGAM` with the L4.2 comparison, the
  out-of-time Scores of every baseline, both ceilings, the five shares, the
  realised defect statistics (`achieved["observed"]`) and the warnings.
- Learning curves at level 4 (`benchmarks/learning_curves.py run
  curves_v04.jsonl --levels 4 --first 3000 --last 3019`; `n_policies` 10 000,
  25 000, 50 000, 100 000 and 200 000; split 0.2): median Scores observed and
  clean of the six L4.2 models, and per $n$ the number of worlds in which
  the observed Score is lower; a refused fit is recorded as NaN with its
  message.
- Score depends on $n$, so Scores are comparable within a level and size
  only (§9).

**Implementation.**

- **`tests/test_acceptance_v04.py`** (new). It generates each world and its
  twin once, fits the L4.1 models on both splits and the L4.2 models on the
  twin, and checks A3, L4.1, L4.2 and L4.3. A2 and the frequency check are
  in the same module. On failure it prints the per-world table: the shares,
  the additive ceiling, the margin of L4.3 (c), the Scores observed and
  clean, the drops, the defect counts and the warnings. A1 lives in the fast
  suite (golden tests, the stream spy, `tests/test_properties.py`).
- **Markers and options** (`tests/conftest.py`, `pyproject.toml`): every
  test of the module is marked `slow` and `v04_acceptance`, and is skipped
  unless both `--runslow` and `--runv04` are given (the pattern of D-124).
  So a routine `pytest --runslow` never scores the worlds 3000–3019; `pytest
  --runslow --runv04 -m v04_acceptance` runs the protocol.
- **Nightly CI** (`.github/workflows/nightly.yml`): a new job `v04` runs
  `pytest --runslow --runv04 -m v04_acceptance` (timeout 120 min), once the
  tuned preset is recorded (D-139, D-140). The jobs `slow` and `drift` stay
  as they are.
- `benchmarks/score_table.py` gains level 4: the rows observed, clean and
  observed→clean per model, `PoissonGLM` and `PoissonGAM` without hc, the
  L4.2 and L4.3 lines. `benchmarks/generation.py` gains level 4 with the
  overview's budget (10 s and 2 GB at 1 000 000 policies) and reports the
  time of the observation layer; the designs expect level 4 at about
  2.5–3 s and 1.3–1.6 GB.

**Runtime** (estimates from the designs, not measured on acceptance
worlds). Per world: two generations of about 2 s; 22 fits (eight models
observed and eight clean on the random split, six observed out of time),
dominated by the flat GAM (3–8 s) and `PoissonGLMM` (3–8 s) three times
each: about 70–110 s. So about 25–40 min for the 20 worlds, A2 about 1–2
min, the frequency check about 5 s; peak about 3 GB (`PoissonGLMM` and the
flat GAM at 160 000 training rows). The tuning confirmation is about 30–50
min per candidate. Measured on 3000–3019 (2026-12-17, one process on a
10-core laptop with 16 GB, `/usr/bin/time -l`): the module took 978.7 s
(16 min 19 s), of which 959.7 s for the table of the twenty worlds (about
48 s per world), 16.3 s for A2 in its seven settings and 2.4 s for the
frequency check; peak resident set 6.06 GB, about twice the designs'
estimate.

**Results** (acceptance run of v0.4, 2026-12-17, commit 188c55d; all 22
tests of `tests/test_acceptance_v04.py` pass):

Twenty acceptance worlds (`dgp_seed` 3000–3019, `seed` = `dgp_seed`, 200 000
policies, Scores on the 40 000-policy test part of the random split); median
over the worlds, and the smallest drop with its world:

| Model | Score observed | Score clean (twin) | Drop, median [min] | Worlds with drop > 0 |
|---|---|---|---|---|
| `LightGBMPoisson` | 0.657 | 0.743 | 0.085 [0.054, 3002] | 20 / 20 |
| `PoissonGLMM` | 0.559 | 0.670 | 0.119 [0.096, 3019] | 20 / 20 |
| `PoissonGLM` without hc | 0.507 | 0.594 | 0.096 [0.077, 3006] | 20 / 20 |
| `PoissonGAM` without hc | 0.546 | 0.600 | 0.057 [0.033, 3011] | 20 / 20 |
| `GammaGLM` (severity) | 0.424 | 0.525 | 0.096 [0.070, 3015] | 20 / 20 |
| `LightGBMTweedie` (pure premium) | 0.480 | 0.592 | 0.104 [0.076, 3005] | 20 / 20 |
| flat `PoissonGLM` (reported) | 0.004 | 0.084 | 0.084 [0.055, 3000] | 20 / 20 |
| flat `PoissonGAM` (reported) | 0.045 | 0.075 | 0.045 [0.003, 3000] | 20 / 20 |

- **A3:** `Oracle` scores exactly 1 for frequency, severity and pure premium
  on every observed part, both splits, in every world; the recomputed
  Excess agrees for every L4.1 fit. No failure.
- **L4.1:** every fit in every world and both splits returned a finite
  positive prediction. The only warnings were the 120 expected D-045
  warnings of the flat `PoissonGLM` and `PoissonGAM` (six per world: random,
  out of time and twin); none unexpected.
- **L4.2:** 20 of 20 worlds for each of the six models (table above; the
  criterion needs 18).
- **L4.3:** (a) `vehicle_model` + `postcode` share median 0.174, smallest
  0.160 (3010); (b) 1 − additive ceiling median 0.338, smallest 0.268
  (3002); (c) frozen-time oracle margin $S_\text{random} -
  S_\text{out\_of\_time}$ median 0.0132, smallest 0.0098 (3018); (d) the
  tail is on in 20 of 20 worlds.
- **A2:** holds in all seven settings on `dgp_seed` 3000 (level 3 with
  missing values MCAR, MAR and MNAR, input errors, duplicates and exposure
  artefacts each alone, and the level-4 preset).
- **Frequency** on 1 000 000 policies (`dgp_seed` 3000, `seed` 3000): $\sum
  N/\sum e$ = 0.08745 against $\sum e\lambda/\sum e$ = 0.08837, −1.04 %
  (about 2.3 sd), within ±2 %.
- Realised defects per world (200 000 policies): 1 927–2 055 copies,
  9.82–9.95 % of eligible cells missing, 90 461–91 576 cells changed by
  input errors, 2 083–2 242 exposure artefacts.

The criteria of v0.1–v0.3 were re-run on the same commit: `pytest --runslow
--runv03` gives 4493 passed and 1 failed, the known severity Wald criterion
in world 1015 (D-071, unchanged from v0.2 and not relaxed); the drift
criterion (`--rundrift -m drift`) gives 12 of 12 in 25.6 min with a peak of
5.2 GB.

## 14. Frozen benchmark (v1.0)

This section is the specification of v1.0. It extends §1–§13 and overrides
them where they disagree; §14.14 is its acceptance protocol, and §14.12 is
the status table that replaces the open list of §11. v1.0 adds no level and
changes no data of levels 0–4: the generator of v0.4 is frozen for major
version 1 (hard invariant 8), and the stage builds around it:

1. the **data freeze**: a manifest of the v0.4 data,
   `tests/golden/frozen_major_1.json`, written in the first commit of the
   stage and checked from then on (D-177, W1 of §14.14);
2. an off-by-default **widening knob** `world_structure` (§14.2), with the
   family-risk statistics FR1 and FR2 and the mark `family-informative`
   (§14.3);
3. the **task suite** `suite-2027.1`: six cells × 20 worlds, 48 open and 72
   hidden tasks of 200 000 policies, and two practice suites (§14.4);
4. **hidden worlds**: every hidden seed derives from one 256-bit master key
   by HMAC-SHA-256, bound to a recorded task descriptor; the sample streams
   of every hidden task are keyed; the test part of a hidden task publishes
   the features, the recorded exposure and the start date only; the truth
   of a hidden task is never stored, and the scoring job regenerates it
   from the key in a hash-pinned environment and refuses to score unless
   world-dependent digests of the regenerated training files equal the
   committed manifest (§14.5, §14.6);
5. the **leaderboard**: float32 `.npy` predictions in a pull request that
   is never merged, validated by a workflow without secrets, scored
   unattended in GitHub Actions by a job in which one step sees the key,
   recorded in an HMAC-authenticated ledger on the branch
   `leaderboard-data` and shown on GitHub Pages; tracks `blind`, `open` and
   `reference` by declaration (§14.7–§14.9);
6. the **public interface at 1.0** (§14.10): 15 entries in
   `insbench.__all__` (14 names and `__version__`), 12 names in
   `insbench.baselines.__all__`, the provisional
   package `insbench.suite`, card schema 5; and **semantic versioning with
   a data clause** (§14.11);
7. **published baseline results** on the open tasks of the suite (D-182)
   and a **draft preprint** (D-180);
8. **CI, the release order and the gates** (§14.13): "Release 1.0.0" is
   merged untagged, the hidden half of the suite is built from that commit,
   the complete manifest is committed, both halves are verified in CI, and
   only then is `v1.0.0` tagged, so the 1.0.0 wheel contains the complete
   manifest (D-164).

The stage ends at version `1.0.0rc1`; the key, the hidden build, the tag,
the PyPI upload and the switch that opens the leaderboard are the owner's
(§14.1). Owner decisions of 2026-12-17, cited as O1–O8 (the owner chose
the recommended option on each of the eight questions of the stage; each
entry is marked owner-approved in `docs/decisions.md`):

- **O1.** Widening is an off-by-default knob plus tracks:
  `world_structure`, with `"narrow"` the default at every level and
  `"wide"`; levels 0–4 stay
  bit-identical; a suite cell uses `"wide"` only at a level that passes its
  level criteria on the fresh worlds `dgp_seed` 4000–4019; FR1 is
  confirmed on the family worlds 10000–10999; blind and open tracks by
  declaration and the mark `family-informative`; if levels 0 and 2 do not
  both qualify, the knob and card schema 5 are removed before `1.0.0rc1`
  and the outcome is "tracks only". The two ranges are registered by the
  lead in a decision entry before any of their worlds is generated
  (D-171 to D-174, approved as to the route; their constants stay
  *(prov.)* until that registration; D-170; §14.2, §14.3, §14.14).
- **O2.** The public interface at 1.0 (D-175, §14.10). Added: `evaluate`,
  `evaluate_severity`, `evaluate_pure_premium`, `Calibration`, `WorldError`
  and `ReproducibilityWarning` at the top level (15 entries: 14 names and
  `__version__`); `Dataset.from_frame(frame, *, claims=None,
  feature_dag=None)`; the knob `world_structure`; the provisional package
  `insbench.suite` and the command `insbench suite`. Breaking:
  `Dataset.claim_count` may be `None` (an unlabelled part); the prediction
  is positional-only in `Task.evaluate`, `Task.evaluate_severity` and
  `Task.evaluate_pure_premium`; `Null.rate` is removed; the constructor
  argument and attribute `params` of the LightGBM baselines become
  `hyperparameters`. Every module other than `insbench` and
  `insbench.baselines` is internal. There is no separate type for an
  unlabelled part: `insbench.suite.load_part` returns a `Dataset`.
- **O3.** CI during the stage (D-185): the owner repairs billing; the repository
  stays private, with the reduced private matrix of `ci.yml`, until
  `1.0.0rc1` and becomes public at rc1; until Actions runs, the lead
  verifies locally (checks L1–L5 of §14.13) and says so in every report.
- **O4.** Key custody and the home of the leaderboard (D-186, D-165): this
  repository. The master key is an environment secret of GitHub Actions
  plus one offline copy held by the owner; scoring is unattended in
  Actions; the ledger is on the branch `leaderboard-data` and the site on
  GitHub Pages. No key exists until the owner creates one; the lead never
  creates, sees or stores a real key. This answers the overview's open
  question "where to keep the hidden seeds and host the leaderboard"
  (§14.5, §14.9).
- **O5.** Two amendments of owner text (D-160; D-161 as far as the start date
  goes). Hard invariant 2 gains one sentence: for hidden suite tasks a
  sample stream may take its entropy from HMAC-SHA-256 of the seed and the
  stream key instead of the seed itself; the default path is unchanged and
  world streams refuse a keyed seed. The overview's "only the features and
  the exposure of the test part are published" gains "and the start date".
  Every hidden task of `suite-2027.1`, `suite-practice` and `suite-tiny`
  has `sample_streams` `"hmac-sha256-v1"`, every open task `"plain"`
  (§14.5, §14.6).
- **O6.** The data freeze as is (D-177): no data change on the default path and no
  new acceptance run of levels 0–4; every constant without a source gets
  the status "frozen, no source" in `docs/calibration.md` and a line in
  `docs/limitations.md`; the readings of D-095 and D-107 are confirmed by
  this decision (§14.12).
- **O7.** The leaderboard rules `2027.1-r1` as drafted, the prediction files
  licensed by the submitter under CC0-1.0, unattended scoring; the
  leaderboard of `suite-2027.1` stays switched off (`LEADERBOARD_ENABLED`
  unset) until the owner opens it, and the owner's practice round on
  `suite-practice` (runbook step 13) is the owner's own switch-on (D-202;
  D-167; the licence field of D-166 and the pipeline of
  D-168; §14.7–§14.9).
- **O8.** D-071 (D-179). The criterion "Severity coefficients" of §10.10 runs on
  1 000 000 policies. The decision was taken after the failure of world
  1015 at 200 000 policies (p = 1.06e-4) and is argued from the tuning
  worlds alone (the measured size of D-071); the result of world 1015 at
  the new size is accepted whatever it is. The same criterion at the same
  size also runs on twenty fresh pre-registered level-0 worlds `dgp_seed`
  5000–5019 with `seed` = `dgp_seed` (§10.10, §14.14).

The overview carries these decisions in its note "Revisions of 2026-12-17
(owner decisions for v1.0)". The other decisions of the stage are D-157 to
D-159, D-161 (except the start date), D-162 to D-164, D-166, D-168 to D-170,
D-176, D-178 and D-180 to D-184; numbers from D-187 on belong to the
implementation.

**Not in v1.0** (D-128, D-170, D-182; §14.12): renewals and cancellations
(renewals go to a post-1.0 experience-rating track; §11 holds their
recorded designs); a review by practising actuaries; co-maintainers;
learning curves on suite cells; baseline results on hidden cells before the
leaderboard opens; a live leaderboard before the owner opens it; an outside
participant on the real suite (the acceptance clause is met on the practice
leaderboard, X10 of §14.14); enforcement of the blind track (tracks are
declared, D-170); `world_structure="wide"` as a default; the publication of
the preprint, which is the owner's.

**Defaults** (D-171, D-177). `world_structure` is `"narrow"` at every level
through `_V10_DEFAULTS`, and a seed of type `int` is the default path (a
`KeyedSeed`, §14.5, is used by the hidden tasks of a suite). At these defaults
every output of v0.4 is unchanged bit for bit: `X` (values and dtypes),
exposure, start dates, `lambda_true`, `mu_true`, `pp_true`, the counts, the
claims table, both splits, the observed data and `clean_data` of defect
tasks, the truth table, the ceilings, every baseline prediction, the files
of `insbench generate`, and every golden file, `rng_raw_streams.json`
included: no stream root is added (D-172), and `"narrow"` opens no new
sub-stream. The proof is the frozen manifest
`tests/golden/frozen_major_1.json` (per golden cell the column digests of
the data and the truth, and the card without its version fields), written
by `tools/frozen_manifest.py` from the v0.4 state and checked by
`tests/test_frozen.py` (D-177). What changes at the defaults is layout
only: card schema 5, whose one new key is `knobs["world_structure"]`
(§14.10, D-178); the column `world_structure` of `list_levels()` (§14.2);
the version (`__version__`, `insbench_version` of a card); and the public
names of §14.10, none of which changes a value.

Where §14 overrides earlier sections:

| Earlier text | Overridden by |
| --- | --- |
| the overview's "Public API" block and its prose (nine names; `claim_count: np.ndarray`; `evaluate(pred_rate, *, on)`) | §14.10 (D-175); the overview is revised to match in its note of 2026-12-17 |
| hard invariant 2 (the entropy of a stream is the seed) | §14.5: the sample streams of a hidden suite task take their entropy from $E$ (D-160, owner-approved amendment); world streams refuse a `KeyedSeed` |
| the overview's roadmap item "only the features and the exposure of the test part are published" | §14.6: and the start date (D-161, owner-approved) |
| §6.1, §10.6, §12.11, §13.11, card (schema 4) | §14.10 (schema 5; schemas 4 and 5 readable, D-178) |
| §5.7, §10.1, §12.1, §13.1, knobs (29 names) and the columns of `list_levels()` | §14.2 (the 30th knob `world_structure`, D-171) |
| §2, §10.2, §12.2, §13.2, streams | §14.2 (sub-streams under `"wide"`, no new root, D-172) and §14.5 (keyed sample streams, D-160) |
| §6, §10.5, §12.9, §13.8, `Dataset` | §14.10 (`claim_count` may be `None`; `Dataset.from_frame`) |
| §8, §10.7, evaluation entry points (`Task.evaluate*`, `insbench.metrics.evaluate*`) | §14.10 (prediction positional-only; top-level `insbench.evaluate`, `evaluate_severity`, `evaluate_pure_premium` with required keywords, D-175) |
| §8.6, §10.8, baselines (`Null.rate`; the LightGBM `params`) | §14.10 (removed; renamed `hyperparameters`) |
| §10.10, criterion "Severity coefficients" (200 000 policies, worlds 1000–1019) | D-179 as amended in §10.10 (1 000 000 policies; in addition the fresh worlds 5000–5019) |
| §11, open items | §14.12 (status table) |
| §9, §10.10, §12.12, §13.12, acceptance | §14.14 (the earlier criteria still hold and are re-run by gate G4) |
| the overview's roadmap items of v1.0 | §14.1 |

**Notation.** The symbols of §1, §12 and §13 keep their meaning. New
symbols (local ones are defined where they are used):

| Symbol | Meaning |
| --- | --- |
| $K$ | the master key of a suite: 32 bytes, stored as 64 hexadecimal characters (§14.5, D-165) |
| $F(\text{key}, f_1, \dots, f_k)$ | $\text{HMAC-SHA-256}(\text{key}, f_1 \,\Vert\, \texttt{0x1F} \,\Vert\, \cdots \,\Vert\, \texttt{0x1F} \,\Vert\, f_k)$, fields in ASCII 0x21–0x7E (§14.5, D-159) |
| $\operatorname{u128}(d)$ | `int.from_bytes(d[:16], "big")`: the first 16 bytes of a digest $d$ as an integer in $[0, 2^{128})$ (§14.5) |
| $T$ | the task key of a hidden task, $F(K, \texttt{insbench.suite.v1}, \texttt{task}, \text{suite}, \text{task}, \texttt{descriptor\_sha256})$ (§14.5, D-159) |
| $a$ | `world_attempt`: the smallest $a \in 0..15$ whose `dgp_seed` builds without `WorldError` (§14.5) |
| $K_\text{mac}$ | the ledger key $F(K, \texttt{insbench.suite.v1}, \texttt{ledger-mac}, \text{suite})$ (§14.9, D-169) |
| $E(\text{seed}, \mathbf k)$ | the entropy of the sample stream with spawn key $\mathbf k = (k_0, k_1, \dots)$ under a `KeyedSeed` (§14.5, D-160) |
| $\operatorname{dig}(v)$ | the column digest of a column $v$, kind `exact` or `float`; of a JSON document, the SHA-256 of its skeleton and the float digest of its floats (`insbench/_digest.py`; §14.6, D-161) |
| $\vartheta_i$ | the row weight $((i \cdot 2654435761) \bmod 2^{32}) / 2^{32}$ of row $i$ in the `wsum` of a float digest (§14.6) |
| $L$ | a level, 0–4 |
| $\text{FR1}_{L,s}$, $\text{FR2}$ | the family-risk statistics: of level $L$ and structure $s$, the mean over worlds of $\max(\text{Score}, 0)$ of the zero-data family prior; of a set of tasks, that of the pair-conditional dictionary model minus $S_\text{ref}$ of the same tasks (§14.3, D-173); $\text{FR1}_L$ and $\text{FR2}_L$ without $s$ are those of the structure of the cells of level $L$ |
| $S_\text{ref}(L, s)$ | the highest mean of $\max(\text{Score}, 0)$ among the fitted baselines of §14.3.4 (three at levels 0–2, four at levels 3–4) on the tuning worlds 0–19 of level $L$ and structure $s$ at 200 000 policies (§14.3.4, D-173); $S_\text{ref}(L)$ without $s$ is that of the structure of the cells of level $L$ |
| $N_\text{w}$, $m_{-i}$, $c_i$ | the number of worlds of a leave-one-out family sample; the mean of $\log\lambda_{w_k}$ over its other $N_\text{w} - 1$ worlds, on the common sample; the exposure-weighted scale of the family prior of world $w_i$ (§14.3.2) |
| $k_\text{dir}$ | the number of leading directions per pair of the dictionary model, 10 *(prov.)* (§14.3.3) |
| $c$ | a cell: its index 0–5 in the order `L0`, `L1`, `L2`, `L3`, `L4`, `L4T` in seed formulas (D-157), otherwise its label (D-167) |
| $w$ | a world of a cell: 1..8 for the open tasks of `suite-2027.1` in seed formulas (D-157); in cell aggregates, any world of the cell |
| $S_w$ | the Score (§8.2, §10.7) of an entry, for one target, on the task of world $w$ of a cell |
| $m_c$, $s_c$ | the mean and the standard deviation (divisor $n - 1$) over the worlds of cell $c$ of $\max(S_w, 0)$ (§14.8, D-167) |
| $n_\text{test}$ | the number of test policies of a task, 40 000 in `suite-2027.1` (D-158) |

Labels: gates G1–G7 and local checks L1–L5 (§14.13); realism checks R1–R3
(§14.2); rules R-FR1 and R-FR2 (§14.3); criteria W1–W5 and the checklist
X1–X14 (§14.14); error codes E101–E900 (§14.7); steps 1–26 of the owner
runbook in `docs/release.md`. A local check L1–L5 is not a level, and cell
labels are always in code font (`L0` … `L4T`). The upper-case names API,
CARD5, CLI, CLOSE, DATA, DOCS, KEYED, LB, OPEN, REL, SUBMIT, SUITE-A, WF
and WIDE-T name the implementation packages of the stage, which own the
files named with them; C1–C3 are the three interfaces of §14.6 fixed before the
implementation.

Letters with another meaning elsewhere: $K$ alone is the master key, not
the number of start days of §12.8 (1 826), and the number of dictionary
directions is $k_\text{dir}$; $T$ is the task key, not the horizon of §12.8
(6 years); $F$ without a subscript is the derivation function, while $F_V$
of §13.6 stays a CDF and the roman F, S, P stay the drift settings of
§12.12; $E$ with two arguments is the keyed entropy, not the exponential
draw $E$ of §4; $a$ without a subscript is `world_attempt`, while $a_i$
stays the intercept of §12.8; $L$ is a level here, not the licence years
$L$ of §4; $c$ is a cell, while $c_j$ (§1) and $c^*$ (§8) keep their
meaning and $c_i$, with a world index, is the scale of FR1; $w$ alone is a
world, while $w$ with a component subscript stays a nominal weight (§1,
§12); $S_w$ with a world subscript is a Score, like $S_s$ of §13.12, while
$S_i$ with a policy subscript stays the total amount of §10.7 and $S$ alone
the additive basis of §5.4; $m_c$ and $s_c$ carry a cell subscript, while
$m_r$ (§4.3), $m_b$ (§12.4) and $s$ (`signal_strength`) keep their meaning,
except that $s$ as the second index of $\text{FR1}_{L,s}$,
$S_\text{ref}(L, s)$, $\mathcal K_{L,s}$ and $t(L, s, w)$ is a structure,
`"narrow"` or `"wide"` (§14.3.1); $N_\text{w}$ is a number of worlds, not a
claim count; $\mathbf k$ is a spawn key, not the start day $k_i$ of §12.8.
Local letters keep the meaning given where they are used: in §14.2.2–§14.2.6
$T$ is a target and $c$ a candidate of the wide `nonlin` (in §14.2.5 also
the coefficient noise of §5.3), and in §14.2.10 $w$ is a width; in
§14.3.3–§14.3.4 $T$ is a set of tasks, $T_p$ a score statistic and
$k_\text{pca}$ the number of components of the second line; in §14.8.1 $t$
is the truth, $w$ the weight and $p$ the Tweedie power of a target.

### 14.1 Stage overview, deliverables and reserved seeds

Decisions: D-157, D-164, D-181, D-185 (owner), D-186 (owner). The stage is
worked on the branch `stage/v1.0`, cut from `main` at 9b877de; a draft
pull request `stage/v1.0` → `main` stays open so that CI runs from the
moment Actions does (D-185). The stage creates no tag, no release, no
secret, no key other than the public practice key
`000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`, no
PyPI upload and nothing public.

**Deliverables.** The roadmap items of v1.0 in the overview, against what
the stage delivers at `1.0.0rc1` and what only the owner does (step $n$ =
step of the owner runbook in `docs/release.md`):

| Roadmap item (overview, v1.0) | Delivered by the stage | Only the owner |
| --- | --- | --- |
| Task suite `suite-2027.1`: levels × worlds, part of the worlds hidden | the definition of `suite-2027.1`: six cells × 20 worlds, 48 open and 72 hidden tasks (D-158, §14.4); its open half built and its manifest committed with `status` `"open-only"` (D-164, §14.6); the practice suites `suite-practice` and `suite-tiny` (§14.4); `insbench.suite` and `insbench suite`, provisional (§14.10) | creating the key (step 17); the hidden build (step 19); merging the manifest pull request (step 20); publishing the release `suite-2027.1` (step 22) |
| Hidden worlds: unpublished random 128-bit seeds kept in CI secrets; only the features, the exposure and the start date of the test part published; the sample seed of a hidden world secret | the derivation of every hidden seed from $K$ (D-159, §14.5); keyed sample streams `"hmac-sha256-v1"` for every hidden task, the secret relabelling and the renumbering of claims (D-160, §14.5); the published files and the manifest (D-161, §14.6); no stored truth and the truth gate (D-162, §14.6); the pinned scoring environment (D-163, §14.9) | creating $K$ in the owner's own terminal and storing it as the secret `INSBENCH_SUITE_KEY` of the environments `suite-2027-1` and `suite-2027-1-build`, with one offline copy (step 17; D-186) |
| Widening of the structural randomisation, or separate open and blind tracks | both: the knob `world_structure` and the wide family (D-171, D-172, §14.2); the family-risk statistics and the mark `family-informative` (D-173, §14.3); the acceptance of the wide family (D-174, §14.14.2); the tracks `blind`, `open` and `reference` by declaration (D-170, §14.8) | nothing further (the route is owner-approved) |
| Leaderboard: predictions by pull request, scored in GitHub Actions, a table on GitHub Pages | the submission format (D-166, §14.7); the rules `2027.1-r1` (D-167, §14.8); the workflows, the ledger and the site (D-168, D-169, §14.9); the rehearsal with `LocalForge` and the practice key (X5 of §14.14) | Actions billing (step 1); action pinning and token settings (steps 2–3); the repository public at rc1 (step 8); rulesets, vulnerability reporting, Pages, environments, variables and labels (steps 9–13); opening the leaderboard (step 25) |
| Published results of the baseline models | the seven reference rows of D-170 on the 48 open tasks, with the class ceilings and the standard deviations of paired differences, in `docs/results/suite-2027.1-open.md` (D-182) | none: the reference entries on the hidden cells are scored by the leaderboard when it opens (step 25) |
| Draft preprint with the methodology; the human publishes it | the draft in `docs/paper/` (D-180) | authors, whether and where to publish, any announcement (step 26) |
| API stabilisation and the switch to semantic versioning | the public interface and card schema 5 (D-175, D-178, §14.10); the stability contract and `VERIFIED_NUMPY` (D-176, §14.11); `release.yml` and `tools/release_check.py` (D-181, §14.13) | the PyPI pending publisher (step 15); merging "Release 1.0.0" (step 18); the tag `v1.0.0` and the approval of the PyPI run (step 23); merging "Start 1.0.1.dev0" (step 24) |
| Acceptance: an external participant submits a result without help from a maintainer | the practice suites, the documentation site and the practice leaderboard | finding one outside person and the practice round in public (step 14; X10) |
| Acceptance: generation of the whole suite is reproduced in CI | `suite-open.yml` and the verify mode of `suite-hidden.yml` (§14.9, §14.13) | starting gate G5 on the release commit (step 21; X11) |

**Version line** (D-157, D-164, D-181). PEP 440 versions in
`pyproject.toml` and `insbench/__init__.py`:

| Version | Commit | Made by |
| --- | --- | --- |
| `1.0.0.dev0` | the first commit of the stage | lead |
| `1.0.0rc1` | the last commit of the stage; the stage pull request is merged into `main` (step 7) and the repository becomes public (step 8) | lead; the owner merges |
| `1.0.0rc2`, `1.0.0rc3`, … | repairs of findings of the gates on runners or of the practice round (X9, X10) | lead; the owner merges |
| `1.0.0` | "Release 1.0.0", merged untagged (commit X, step 18); the manifest commit X+1 (step 20); the tag `v1.0.0` at X+1 after gates G1–G7 (§14.13), by the owner only (step 23) | owner |
| `1.0.1.dev0` | "Start 1.0.1.dev0" (step 24) | lead; the owner merges |

No rc version is tagged or uploaded: `release.yml` reacts to tags matching
`v[0-9]+.[0-9]+.[0-9]+` only (D-181).

**Reserved seeds** (D-157). One list for every range of `dgp_seed` that has
a use of its own:

| `dgp_seed` | Use | Registered by |
| --- | --- | --- |
| 0–99 | tuning and probes | D-023 |
| 100–199 | the margin test of the wide candidate rule (§14.2), nothing else | D-157 |
| 1000–1019 | acceptance of v0.1 and v0.2 (§9, §10.10), including the D-071 criterion at 1 000 000 policies | D-023; D-179 |
| 2000–2019 | acceptance of v0.3 (§12.12) | D-090 |
| 3000–3019 | acceptance of v0.4 (§13.12) | D-129 |
| 4000–4019 | acceptance of the wide family, W2 (§14.14.2) | the registration entry of D-174 |
| 5000–5019 | fresh worlds of the D-071 criterion (D-179, §10.10) | D-179 |
| 10000–10999 | family worlds: the FR1 confirmation (W3) and the `WorldError` scan (W5) (§14.3, §14.14); the reference row `family-dictionary` learns its dictionary from the tuning worlds 20–99, not from this range (§14.3.5) | the registration entry of D-174 |
| 27 100 000–27 199 999 | open tasks of `suite-2027.1`: `dgp_seed` $= 27\,100\,000 + 1000c + w$, `seed` = `dgp_seed` + 500, $c = 0..5$, $w = 1..8$ (§14.4) | D-157 |
| 27 900 000–27 949 999 | open tasks of `suite-practice`: `dgp_seed` $= 27\,900\,000 + 1000c + 1$, `seed` = `dgp_seed` + 500, one open task per cell (§14.4) | D-157 |
| 27 950 000–27 999 999 | open tasks of `suite-tiny`: `dgp_seed` $= 27\,950\,000 + 1000c + 1$, `seed` = `dgp_seed` + 500, one open task per cell (§14.4) | D-157 |

- No range of this table from 1000 on is used for tuning or probes (the
  sense of D-023); tuning and probes use `dgp_seed` 0–99, and 0–199 only
  for the margin test of the wide candidate rule.
- No world of 4000–4019, 5000–5019 or 10000–10999 is generated, loaded or
  scored before its registration entry is committed: 4000–4019 and
  10000–10999 by the registration entry of D-174 (step 5 of D-174); 5000–5019
  by D-179 itself, committed with its test before any world of the range
  exists and before world 1015 is run at 1 000 000 policies. After
  registration they are generated only by the tests and the tool named in
  §14.14.1.
- The worlds of hidden tasks are not in this table: their `dgp_seed` and
  `seed` are 128-bit values derived from $K$, or from the practice key for
  the practice suites (§14.5).

Levels 0–4 are those of v0.4, and §14 adds no criterion to them, except
that the D-071 criterion of §10.10 runs on 1 000 000 policies and, in
addition, on the worlds 5000–5019 (D-179).

### 14.2 Knob `world_structure` and the wide family

Decisions: D-171 (the knob; owner-approved as to the route),
D-172 (the wide family), D-174 (tuning, realism, registration; owner-approved
as to the route), D-177 (the condition number is recorded here), D-157 (worlds).
v1.0 adds a second generator family for levels 0–4, selected by one knob. At
its default `"narrow"` every world is that of v0.4, bit for bit. Under
`"wide"` a world draws its *structure* (which features act, which shape
family each monotone feature follows, the driver-age valley, which pairs
interact) from new sub-streams of `dgp_seed`; the knob value is public and the
same in every task of a suite cell. A suite cell uses `"wide"` only at a level
in `WIDE_LEVELS` (§14.4, cell overrides). Every constant of §14.2.10 is
*(prov.)* until the registration entry of §14.2.11, step 5.

Two names are used in the documentation: "level $L$" is the preset (structure
`"narrow"`: the README, every report of v0.1–v0.4); "suite level $L$" is the
preset with the overrides of its suite cells (§14.4). No level, preset or
`LevelPreset` changes; `make_task(level, ..., overrides={"world_structure":
"wide"})` needs no new argument.

#### 14.2.1 The knob

| Knob | Kind | Valid values | Default | Unit | Meaning |
| --- | --- | --- | --- | --- | --- |
| `world_structure` | structure | `"narrow"`, `"wide"` (`config.WORLD_STRUCTURES`) | `"narrow"` at every level | — | the family that draws the structure of the world: `"narrow"` the family of §5, §10.3 and §12 (v0.1–v0.4); `"wide"` the family of §14.2.4–§14.2.7 |

- **Position.** The field `world_structure: str` is appended to `Knobs` after
  `exposure_error_rate`: it is the 30th knob, and `KNOB_NAMES` grows from 29
  to 30 names. The card's `knobs` has 30 keys (card schema 5, §14.10, D-178).
- **New constants** in `insbench/config.py`, both in `config.__all__`:

  ```python
  WORLD_STRUCTURES: Final[tuple[str, ...]] = ("narrow", "wide")
  WIDE_LEVELS: Final[frozenset[int]] = frozenset({0, 1, 2, 3, 4})  # (prov.)
  ```

  `WIDE_LEVELS` is *(prov.)*: the registration entry (§14.2.11, step 5)
  narrows it to the candidate levels, and the acceptance (§14.14, W2 and W5)
  narrows it further to the accepted levels. The cells `L4` and `L4T` share the
  decision of level 4 (§14.4).
- **Default** through a new block, spliced into the presets of levels 0–2 and
  into `_LEVEL_3_KNOBS` and `_LEVEL_4_KNOBS` exactly as `_V04_DEFAULTS` is:

  ```python
  _V10_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType({"world_structure": "narrow"})
  ```

- **Coercion** (`Knobs.__post_init__`, as `missing_mechanism`, §13.1):
  `_as_choice("world_structure", value, WORLD_STRUCTURES, upper=False)`. A
  `numpy.str_` is stored as a plain `str`. A non-string raises `TypeError`
  (`world_structure must be a str, 'narrow' or 'wide', got 1 (int)`); another
  string raises `ValueError` with the closest value
  (`world_structure must be 'narrow' or 'wide', got 'Wide' (did you mean
  'wide'?)`; `'fixed'` gives `'wide'`, `'NARROW'` gives `'narrow'`).
- **Cross-constraint** (`Knobs.__post_init__`, right after the coercion):
  `world_structure == "wide"` with `interaction_order != 2` raises
  `ValueError("world_structure 'wide' requires interaction_order 2, got
  interaction_order = 3")`, whatever the inter weight and `n_interactions`.
  Order-3 terms are not widened (§14.2.7).
- **Level check** (`resolve_knobs`, after `Knobs(**values)`, the last check):
  `world_structure == "wide"` at a level not in `WIDE_LEVELS` raises

  ```python
  ValueError(
      f"world_structure 'wide' is not available at level {level}; "
      f"it is available at levels {', '.join(map(str, sorted(WIDE_LEVELS)))}"
  )
  ```

  `Knobs` does not know the level, so this check lives in `resolve_knobs`;
  every public path (`make_task`, and `insbench generate` through it)
  resolves knobs there. While `WIDE_LEVELS` holds all five levels the check
  never fires; its test patches `WIDE_LEVELS`.
- **Order of the checks** (`resolve_knobs`): the order of §13.1; then, as a
  sixth step, `world_structure` and its cross-constraint; then the level
  check.
- **`list_levels()`** gains one column `world_structure` (`object` dtype,
  `_OBJECT_KNOBS`), after `exposure_error_rate`, `"narrow"` in rows 0–4. The six
  fixed columns `level`, `name`, `since`, `available`, `structure`,
  `description` are unchanged; the frame has $6 + 30$ columns. The hygiene
  test of D-183 (`tests/test_hygiene.py`) asserts that `set(KNOB_NAMES)` is
  disjoint from these six names. `insbench levels` prints one more line per
  level (§14.10).
- **`FUTURE_KNOBS`** stays empty. Within major 1 a later version may add a
  value of the knob (a widened range, D-176); the meaning of `"narrow"` and of
  `"wide"`, including every constant of §14.2.10 after registration, never
  changes.

#### 14.2.2 Streams

Decision: D-172. No root is added: `rng.STREAMS` and `rng_raw_streams.json`
stay byte-identical. The new streams are sub-streams
(`world_stream(dgp_seed, root, *path)`, §2), created only when used (D-024)
and only under `"wide"`.

| Stream | Domain | Draws, in order | Created iff | Consumer | Used for |
| --- | --- | --- | --- | --- | --- |
| `lin/<f>/wide`, `sev_lin/<f>/wide` (the nine truth features) | world | one `random(2)` | `"wide"` and the component's weight > 0 | `build_lin` | $y_{f,1}$: activity; $y_{f,2}$: level scale (categorical $f$; drawn and unused for a numeric $f$) |
| `nonlin/<f>/wide` (the four smooth features) | world | one `random(7)` | `"wide"`, $w_\text{nonlin} > 0$ | `build_nonlin` | candidate 0: $v_0, \dots, v_6$ (§14.2.5) |
| `nonlin/<f>/wide/c<cc>`, `cc` = `01` … `49` | world | one `random(7)` | `"wide"`, $w_\text{nonlin} > 0$, frequency, and candidates $0, \dots, cc - 1$ all failed the floor | `build_nonlin` | candidate $cc$ |
| `sev_nonlin/<f>/wide` | world | one `random(7)` | `"wide"`, $w_\text{nonlin} > 0$ | `build_nonlin` | candidate 0 (the severity has no floor) |
| `inter/pairs_wide`, `sev_inter/pairs_wide` | world | one `random(35)` | `"wide"`, $w_\text{inter} > 0$ | `select_terms` | ranks of the 35 entries of `WIDE_PAIRS` (§14.2.6); replaces `inter/pairs` |
| `inter/term_<kk>/wide`, `sev_inter/term_<kk>/wide` | world | one `random(9)` | `"wide"`, $w_\text{inter} > 0$, and step B adopted (§14.2.6) | `build_inter` | $x_0$ (combination), then per factor in pair order $x_\text{form}, x_{p1}, x_{p2}, x_\text{or}$ |

- **Under `"narrow"`** none of these streams is created, and every v0.4
  stream is read by the same calls in the same order. Tests: the frozen
  manifest `tests/golden/frozen_major_1.json` (D-177); every golden file unchanged; the
  stream-spy tests of `tests/test_world.py`
  (`test_level_0_uses_only_the_reference_and_lin_streams`,
  `test_level_1_uses_no_step_and_no_interaction_streams`,
  `test_level_2_uses_the_documented_streams_in_the_documented_order`,
  `test_zero_weight_components_use_no_streams`) pass unchanged.
- **Under `"wide"`** every v0.4 world stream that the narrow world of the same
  knobs reads is read with the same number of draws, except `inter/pairs` and
  `sev_inter/pairs`, which are not read, and the term streams
  `inter/term_<kk>` and `sev_inter/term_<kk>`, which are read as §5.4 reads
  them for the pair the wide selection picked (one uniform, one normal per
  level of each categorical factor, one more uniform), so their draw counts
  follow that pair (D-195). One call changes its arguments, not
  its draw: the magnitude of a numeric `lin` feature is read as
  `uniform(0.0, 1.0)` (the one 53-bit double that v0.4 maps by
  `uniform(0.3, 1.0)`; `uniform(0.0, 1.0)` equals `random()` bit for bit).
  `nonlin/<f>` is read once per world, whatever the number of candidates.
- **Order of creation under `"wide"`** (it fixes what a stream spy sees; each
  stream is its own generator, so it changes no value): `lin`: the v0.4
  streams in v0.4 order, then `lin/<f>/wide` for the nine features in the
  order `(*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)`; `nonlin`: `nonlin/<f>`
  for the four features of `SMOOTH_FEATURES`, then for $c = 0, 1, \dots$ up to
  the accepted candidate the candidate streams of the four features in
  `SMOOTH_FEATURES` order, then `nonlin/steps_<f>` as in v0.4; `inter`:
  `inter/pairs_wide`, then per selected term `inter/term_<kk>` and, under step
  B, `inter/term_<kk>/wide`. The severity follows with the `sev_` roots, after
  every frequency stream, as in v0.4.
- **The drift world** (target `"drift"`, §12.8) creates no new stream: it
  reads `drift_lin`, `drift_nonlin` and `drift_inter/term_<kk>` as in v0.4
  (numeric `drift_lin/<j>` by `uniform(0.0, 1.0)` in a wide world) and copies
  every value that the base world drew from a wide stream (§14.2.7).
- **Collision test.** The new sub-names `wide`, `pairs_wide` and `c01` …
  `c49` join the crc32 collision test of every root and sub-name; it lives in
  `tests/test_wide_world.py` (§14.2.13).

#### 14.2.3 Notation and shared helpers

For a uniform $x \in [0, 1)$:

$$
\operatorname{u}(a, b; x) = a + (b - a)\,x,
\qquad
\operatorname{lu}(a, b; x) = a \exp\big(x \log(b/a)\big),
$$

the second a log-uniform variate on $[a, b)$. Both are computed on Python
floats with `math.exp` and `math.log` by `uniform_at(low, high, x)` and
`log_uniform_at(low, high, x)` of `insbench/components/shapes.py` (new,
internal).

**Data range** of a numeric feature $f$ on $R$ (`data_range(reference,
feature) -> tuple[float, float]`). With $v_1 < \dots < v_m$ the distinct raw
values of $f$ on $R$ and $C(v)$ the number of policies of $R$ with a value
$\le v$ (`Reference.distinct`), integer arithmetic:

$$
Q_{01} = \min\{v_i : 100\, C(v_i) \ge n_R\},
\qquad
Q_{99} = \min\{v_i : 100\, C(v_i) \ge 99\, n_R\},
\qquad
t_{01} = t_f(Q_{01}),\ t_{99} = t_f(Q_{99}),
$$

with $t_f$ the transform of §5.1. If $t_{99} \le t_{01}$ the world is refused
with `WorldError(f"the data range of {feature!r} on the reference sample is
empty")` (it does not happen at the default $n_R$). The rescaled argument is
$u_f(t) = \min(\max((t - t_{01})/(t_{99} - t_{01}), 0), 1)$. The shapes act on
the data range, not on the logical range: 64 % of the policies have
bonus-malus 50, and a shape whose bend lies where no policy is would be
standardised into a spike (D-027).

`check_world_structure(value) -> str` (`shapes.py`) validates the keyword
`world_structure` of the builders with the messages of §14.2.1.

#### 14.2.4 Component `lin`

For a target $T \in$ {`"frequency"`, `"severity"`} and
`root = stream_root("lin", T)`:

$$
x_j \text{ from } \texttt{<root>/<j>},\quad
|b_j| = \operatorname{lu}(0.5, 1; x_j)
\quad (\text{the six numeric } j);
\qquad
(y_{f,1}, y_{f,2}) \text{ from } \texttt{<root>/<f>/wide}
\quad (\text{the nine truth features } f),
$$

$$
a_f = \begin{cases} 1 & f \in \texttt{CORE\_FEATURES} = (\texttt{driver\_age}, \texttt{bonus\_malus}) \\ \mathbb 1[y_{f,1} < 0.9] & \text{otherwise} \end{cases}
\qquad
b_j = \begin{cases} \operatorname{sign}_T(j)\, |b_j| & a_j = 1 \\ +0.0 & a_j = 0 \end{cases}
$$

$$
s_v = \operatorname{lu}(0.5, 1.25; y_{v,2}),
\qquad
\gamma_{v,l} = \begin{cases} \tau_v\, s_v\, \xi_{v,l} & a_v = 1 \\ +0.0 & a_v = 0 \end{cases}
\quad (\text{categorical } v),
$$

with $\operatorname{sign}_T$ = `LINEAR_SIGNS[T]` (§5.1, §10.3), $\tau_v$ =
`LEVEL_SD`, and $\xi_{v,l}$ the v0.4 normals of `<root>/<v>`
(`standard_normal(len(CATEGORIES[v]))`, drawn also when $a_v = 0$). An inactive
effect is a positive zero, never $-0.0$. $y_{j,2}$ of a numeric feature is
drawn and unused, so the nine wide streams have one layout. Then
$r_\text{lin}$, its centre and scale, and $z_\text{lin} =
\operatorname{std}(r_\text{lin})$ exactly as §5.2; the degeneracy guard of
`build_lin` uses the scale 0.5 (the lower end of the wide range) instead of
0.3. The two core coefficients are never zero, so $r_\text{lin}$ is never
constant for lack of an effect.

The drift `lin` of a wide world: see §14.2.7.

#### 14.2.5 Component `nonlin`

For a target $T$, `root = stream_root("nonlin", T)`, the four features $f$ of
`SMOOTH_FEATURES` and their classes `TARGET_SHAPES[T][f]`.

**v0.4 draws, read once per world.** From `<root>/<f>`: six knot uniforms
(`random(6)`), ten normals $\xi$ (`standard_normal(10)`), and the weight draw
$\omega^\circ_f$ = `uniform(*SMOOTH_WEIGHT_RANGE[f])`, exactly as v0.4. They
serve every candidate.

**Candidates.** Candidate $c \in \{0, \dots, 49\}$ (`N_CANDIDATES = 50`) reads
seven uniforms $(v_0, \dots, v_6)$ per feature: from `<root>/<f>/wide` for $c =
0$ and from `<root>/<f>/wide/c<cc>` with `cc = f"{c:02d}"` for $c \ge 1$. $v_6$
is spare: drawn, never read, so the draw count does not depend on the family.

**Monotone features** (frequency: `vehicle_age` decreasing, `bonus_malus` and
`density` increasing; severity: `vehicle_age` and `density` decreasing,
`bonus_malus` increasing):

- activity $a_f = \mathbb 1[v_0 < 0.9]$; weight $\omega_f = \omega^\circ_f$ if
  $a_f = 1$, else $0.0$;
- family $F_f$ = `FAMILIES[min(floor(6 * v_1), 5)]`, with
  `FAMILIES = ("anchor", "convex", "concave", "sigmoid", "hinge", "cap")`
  (`shapes.py`), each with probability 1/6;
- with $u = u_f(t)$ (§14.2.3):

| Family | $g(u)$ | Parameters |
| --- | --- | --- |
| `anchor` | — (the v0.4 anchor $a(t)$ of §5.3, §10.3 for $f$ and $T$, as a function of $t$) | none |
| `convex` | $u^p$ | $p = \operatorname{lu}(1.5, 4; v_2)$ |
| `concave` | $1 - (1 - u)^p$ | $p = \operatorname{lu}(1.5, 4; v_2)$ |
| `sigmoid` | $1 / \big(1 + \exp(-(u - m)/w)\big)$ | $m = \operatorname{u}(0.2, 0.8; v_2)$, $w = \operatorname{lu}(0.03, 0.15; v_3)$ |
| `hinge` | $\max(0, u - m)$ | $m = \operatorname{u}(0.2, 0.7; v_2)$ |
| `cap` | $\min(u, m)$ | $m = \operatorname{u}(0.3, 0.8; v_2)$ |

- the anchor of the world is $a_f(t) = +g(u_f(t))$ for an increasing class and
  $a_f(t) = -g(u_f(t))$ for a decreasing one; for the family `anchor` it is
  the v0.4 anchor itself.

**Driver age** (the valley; both targets). Always active ($v_0$ and $v_1$ are
drawn and unused); $\omega_f = \omega^\circ_f \sim \text{Uniform}(2, 3)$ as in
v0.4; anchor

$$
a(A) = e^{-(A - 18)/\tau} + \rho\, \max\Big(0, \frac{A - A_r}{90 - A_r}\Big)^{q},
\qquad
\tau = \operatorname{lu}(5, 11; v_2),\ A_r = \operatorname{u}(30, 45; v_3),\
q = \operatorname{u}(1.5, 3; v_4),\ \rho = \operatorname{lu}(0.5, 1.5; v_5).
$$

The v0.4 anchor ($\tau = 8$, $A_r = 30$, $q = 2$, $\rho = 1$) lies inside this
band. $a$ is convex (a sum of convex functions), so it has one minimum.

**Then, unchanged (§5.3).** $\beta^\text{anchor}$ = the least-squares fit of
the world's anchor on the 1001-point grid of $[l_f, h_f]$ with the world's
knots: `fit_anchor(feature, knots, *, target="frequency", anchor=None)` gains
the keyword `anchor` (a callable $t \mapsto a(t)$; `None` is the v0.4 anchor,
so narrow calls are unchanged). Then the coefficient noise $c =
\beta^\text{anchor} + 0.5\, \operatorname{sd}(\beta^\text{anchor})\, \xi$, the
constraint $C_f$ (the valley rule with $i_0$ of $\beta^\text{anchor}$),
saturation on the coefficients, standardisation, the weight $\omega_f$, and
$g_\text{smooth} = \operatorname{std} \sum_f \omega_f \tilde f_f$, the step
part and $z_\text{nonlin}$. Because $C_f$ enforces the class, every shape of a
wide world has the class `TARGET_SHAPES[T][f]`, and `SmoothShape` needs no
validator change. An inactive shape is built in full and enters with
$\omega_f = 0.0$ (allowed: only finiteness of the weight is checked).

**The non-linearity floor** (frequency only). For candidate $c$, with
$g^{(c)}_\text{smooth}$ = `component.smooth_part(reference.view)` of the
component built from candidate $c$,

$$
\nu(c) = 1 - \texttt{linear\_share}\big(R,\ g^{(c)}_\text{smooth}\big)
$$

(`insbench.components._features.linear_share`, the $R^2$ of the least-squares
fit on the linear design on $R$). The world uses the smallest $c$ with
$\nu(c) \ge$ `NU_MIN` $= 0.15$; candidates are built in order and the first
that qualifies ends the search. If none of the 50 qualifies:

```python
WorldError(
    f"none of the {N_CANDIDATES} structure candidates of the wide nonlin component "
    f"reaches the non-linear share NU_MIN = {NU_MIN} on the reference sample "
    f"(largest {largest:.6f} at candidate {best})"
)
```

The suite's attempt counter (D-159) then moves to the next `dgp_seed`. The
floor reads $g_\text{smooth}$ only, not the step part, so the accepted
candidate does not depend on `step_share`. The severity uses candidate 0 and
computes no $\nu$. The floor makes the level-1 criterion of §9 (additive −
linear ≥ 0.08) likely, not certain; W2 (§14.14) is the test.

#### 14.2.6 Component `inter`

**Step A** (always part of `"wide"`). The pairs are

```python
ALL_PAIRS: Final = tuple(itertools.combinations((*NUMERIC_FEATURES, *CATEGORICAL_FEATURES), 2))
EXCLUDED_PAIRS: Final = frozenset({("driver_age", "licence_years")})
WIDE_PAIRS: Final = tuple(pair for pair in ALL_PAIRS if pair not in EXCLUDED_PAIRS)  # 35 pairs
```

(14 numeric × numeric, 18 numeric × categorical, 3 categorical × categorical;
factors in the order of the linear design, e.g. `("vehicle_age", "density")`,
not the whitelist's `("density", "vehicle_age")`). For a target $T$,
`select_terms` reads `random(35)` from `<root>/pairs_wide` and returns
`argsort(ranks, kind="stable")[:n_interactions]`, positions in `WIDE_PAIRS`
(prefix-stable in `n_interactions`, as §5.4). `<root>/pairs` is not read.
Every selected term is drawn from `<root>/term_<kk>` exactly as §5.4: the
weight `uniform(0.5, 1.5)`, one `standard_normal(len(CATEGORIES[v]))` per
categorical factor in factor order, then `random()` for the sign. Factors,
product, the youth prior of D-054 (the term holding `driver_age` and
`vehicle_power`, index 2 of `WIDE_PAIRS` counted from 0, has the reversed driver-age
factor and sign $+1$), residualisation on $[D_\text{cat}, S]$ (D-063),
standardisation and the guards `MAX_CONDITION`, `MIN_RESIDUAL_SHARE`,
`MIN_RELATIVE_SD` are those of §5.4 and §10.3, unchanged.

`InterComponent` gains the field `pairs: str = "whitelist"`, with values
`"whitelist"` (the term indices refer to `WHITELISTS[order]`, v0.4) and
`"wide"` (they refer to `WIDE_PAIRS`; requires `order == 2`). The validator
checks `term.features == list[term.index - 1]` against the list that `pairs`
names; `positions` and `build_inter(..., positions=...)` refer to the same
list. `to_dict` writes `"pairs": "wide"` only for a wide component (the v0.4
card is unchanged); `from_dict` reads it with the default `"whitelist"`.

**Step B** (forms and combinations). Adopted only if the step-B rule holds
(§14.2.11, step 1f); until then it is code behind the private module constant
`insbench.components.inter._WIDE_FORMS: bool = False`, which `wide_tuning.py
stepb` (§14.3.8) sets in its own process. The registration entry
(§14.2.11, step 5) fixes the outcome: if adopted the constant is removed and
step B is unconditional under `"wide"`; otherwise the constant, the stream
`term_<kk>/wide` and every line of this paragraph are deleted before
registration.

For term $k$ with factors $(a, b)$, `random(9)` from `<root>/term_<kk>/wide`
gives $x_0$, then for each factor in factor order $(x_\text{form}, x_{p1},
x_{p2}, x_\text{or})$; the four uniforms of a categorical factor are drawn and
unused (its factor is the saturated score of §5.4). For a numeric factor $j$
with $v = (t_j - c_j)/\sigma_j$ (the standardisation of §5.4) and $v_0 =
(t_j(Q_q) - c_j)/\sigma_j$, $Q_q = \min\{v_i : C(v_i) \ge q\, n_R\}$ (the
notation of §14.2.3):

| Form | When | $h(v)$ | Parameters |
| --- | --- | --- | --- |
| linear | $x_\text{form} < 0.4$ | $v$ | none |
| threshold | $0.4 \le x_\text{form} < 0.7$ | $\tanh\big(\kappa (v - v_0)\big)$ | $q = \operatorname{u}(0.2, 0.8; x_{p1})$, $\kappa = \operatorname{lu}(2, 6; x_{p2})$ |
| hump | $x_\text{form} \ge 0.7$ | $\exp\big(-(v - v_0)^2 / (2 w^2)\big)$ | $q = \operatorname{u}(0.2, 0.8; x_{p1})$, $w = \operatorname{u}(0.5, 1.5; x_{p2})$ |

$$
\phi_j = o_j \operatorname{sat}\Big(\frac{h(v) - \operatorname{mean}_R h}{\operatorname{sd}_R h}\Big),
\qquad
o_j = \begin{cases} +1 & x_\text{or} < 0.5 \\ -1 & \text{otherwise} \end{cases}
\qquad
p_k = \begin{cases} \phi_a \phi_b & x_0 < 0.6 \ (\text{combination } \texttt{"product"}) \\ \min(\phi_a, \phi_b) & \text{otherwise } (\texttt{"minimum"}) \end{cases}
$$

The youth term always uses the product; its forms are monotone (a hump draw
becomes a threshold with the same uniforms), the driver-age factor is
$-\operatorname{sat}(\cdot)$ (reversed, $o$ ignored), the other factor has $o
= +1$, and the sign is $+1$. The moments, residualisation and guards then
act on $p_k$ as on the product of §5.4. The term's card entry gains
`"forms"` (per numeric factor `{"form", "q", "kappa" | "width", "orientation"}`,
the linear form written as `{"form": "linear", "orientation": o}`) and
`"combine": "minimum"`, written only off the product.

**The step-B rule** (D-172; fixed before step A exists). Let $A(\cdot)$ be the mean,
over tuning worlds 0–9 at level 2 under `"wide"` (200,000 policies, `seed`
0, `split("random", test_size=0.2)`), of $S_\text{dict} - S_\text{LGBM}$:
the Score of the pair-conditional dictionary model of §14.3.3
($k_\text{dir} = 10$ per pair) minus that of `LightGBMPoisson()`. Step B is adopted if and only if

$$
A(\text{step A}) - A(\text{step A + B}) \ge 0.010\ \textit{(prov.)}
$$

and step A + B breaks no level criterion of §14.2.11, step 1c that step A
alone meets. The first condition is measured by `wide_tuning.py stepb`
(§14.2.11, step 1f), the second by the level tools run through
`wide_tuning.py forms` (§14.3.8); it is measured only if the first holds. A
criterion that is not measured for both leaves the rule open. Rejecting step
B also deletes its constants (`FORM_PROBABILITIES` and the ranges of the
forms).

**Not widened** (D-172): `interaction_order` 3 (the cross-constraint of
§14.2.1), the weight range, the number of terms (`n_interactions`, ≤ 8).

#### 14.2.7 Severity, drift, and what is not widened

- **Severity** (§10.3). The severity world has its own wide structure from
  the `sev_` sub-streams of §14.2.2, with the classes and signs of the
  severity (`SEVERITY_LINEAR_SIGN`, `SEVERITY_SHAPES`): `lin` as §14.2.4,
  `nonlin` as §14.2.5 with candidate 0 and no floor, `inter` step A (and
  step B if adopted). The frequency and severity structures of one world are
  independent draws; `corr_log_lambda_log_mu` (§14.2.12) is reported, not
  constrained.
- **Drift** (§12.8, D-104). A drift world of a wide world has the base
  world's structure: `build_lin(..., target="drift", base=lin)` copies $a_f$
  and $s_v$ from `base`; `build_nonlin(..., target="drift", base=nonlin)`
  copies the accepted candidate, activity, family and parameters of every
  feature; `build_inter(..., target="drift", positions=base.positions,
  world_structure="wide", base=inter)` reuses the positions in `WIDE_PAIRS`
  and, under step B, copies forms, parameters and combination. The drift
  world draws only what v0.4 draws (magnitudes, level normals, knots, noise,
  weights, scores, signs) from the `drift_` roots, computes no $\nu$ and runs
  no candidate search. `base` is required exactly when `target == "drift"`
  and `world_structure == "wide"`; otherwise passing it raises
  `ValueError("base is only for the drift world of a wide world")`, and
  omitting it raises `ValueError("the drift world of a wide world shares the
  base structure: pass base (spec §14.2.7)")`.
- **Not widened**: the scalars (`signal_strength`, the weights `w_*`,
  `target_freq`, `step_share`, noise), the high-cardinality components
  (§12.4, §12.5), the step features and their thresholds (§5.3), order-3
  interactions, the features and exposures (§4, §12.3), the observation
  layer (§13), the timeline (§12.8). The knob changes `build_world`, `build_severity` and the drift
  world only.

#### 14.2.8 Builders and card keys

| Function | Signature (new keywords last) |
| --- | --- |
| `build_lin` | `build_lin(dgp_seed, reference, *, target="frequency", world_structure="narrow", base=None) -> LinComponent` |
| `build_nonlin` | `build_nonlin(dgp_seed, reference, step_share, *, target="frequency", world_structure="narrow", base=None) -> NonlinComponent` |
| `select_terms` | `select_terms(dgp_seed, order, n_terms, *, target="frequency", world_structure="narrow") -> tuple[int, ...]` |
| `build_inter` | `build_inter(dgp_seed, reference, *, order, n_terms, target="frequency", positions=None, world_structure="narrow", base=None) -> InterComponent` |
| `fit_anchor` | `fit_anchor(feature, knots, *, target="frequency", anchor=None) -> tuple[FloatArray, float]` |

`build_world`, `build_severity` and the drift builder pass
`knobs.world_structure`; with the default every call is the v0.4 call. Card
keys (a narrow card has none of them; schema 5, §14.10):

| Component | Key | Value |
| --- | --- | --- |
| `lin` | `"wide"` | `{"active": {f: bool for the nine features}, "level_scale": {v: float for the three categorical features}}` |
| `nonlin` | `"wide"` | `{"candidate": int, "nonlinear_share": float or null, "anchors": {f: {"active": bool, "family": str, "parameters": {name: float}}}}`; `nonlinear_share` is $\nu$ of the accepted candidate (null for severity and drift); the family of `driver_age` is `"valley"` with parameters `tau`, `onset`, `power`, `rise` |
| `inter` | `"pairs"` | `"wide"` |
| `inter` term | `"forms"`, `"combine"` | step B only (§14.2.6) |

Validators: `LinComponent` refuses a wide component whose inactive feature
has a non-zero coefficient or level effect, or whose core feature is
inactive; `NonlinComponent` refuses `active != (weight > 0)` and an unknown
family. `World.from_dict` rebuilds a wide world from the card alone, without
streams, as for a narrow world.

#### 14.2.9 Direction guarantee and class ceilings

- **Direction.** Under `"narrow"` the guarantee of §5.3 and
  `World.main_effect` is unchanged. Under `"wide"` the documentation states:
  "the direction of the main effect is guaranteed for `driver_age` (down to a
  minimum, then up) and `bonus_malus` (non-decreasing) only; any other
  feature may have no effect". Every active monotone shape still has its
  class (the constraint $C_f$ of §5.3), and an active `lin` coefficient its
  sign; an inactive feature has a zero effect. The docstring of
  `World.main_effect` gains this sentence.
- **Class ceilings** (§8.7). The two classes (linear, additive), their
  designs (`linear_class_design`, `additive_class_design`) and
  `class_ceilings` are unchanged and gain no argument; the values change
  because the truth changes. The additive class holds every pair-free
  effect of a wide world (lin, smooth shapes on the 20-knot splines up to
  their approximation error, steps); every selected pair, whitelisted or
  not, lies outside it. The level criteria of §9 keep their thresholds.

#### 14.2.10 Constants

Every value is *(prov.)* (D-172) until the registration entry of §14.2.11,
step 5, which records the final values and the commit; after it they are
frozen with the data (D-177). The upper bound of `WIDE_COEFFICIENT_RANGE`
and the valley band are the first to move under the realism checks (D-172).

| Constant | Module | Value | Meaning |
| --- | --- | --- | --- |
| `WORLD_STRUCTURES` | `config` | `("narrow", "wide")` | values of the knob |
| `WIDE_LEVELS` | `config` | `frozenset({0, 1, 2, 3, 4})` *(prov.)* | levels at which `"wide"` is accepted |
| `CORE_FEATURES` | `components.shapes` | `("driver_age", "bonus_malus")` | always active; the only guaranteed directions |
| `WIDE_ACTIVITY` | `components.shapes` | 0.9 *(prov.)* | $P(a_f = 1)$ outside the core (`lin` and monotone `nonlin`) |
| `WIDE_COEFFICIENT_RANGE` | `components.lin` | $(0.5, 1.0)$, log-uniform *(prov.)* | $\lvert b_j \rvert$ |
| `LEVEL_SCALE_RANGE` | `components.lin` | $(0.5, 1.25)$, log-uniform *(prov.)* | $s_v$ |
| `FAMILIES` | `components.shapes` | `anchor`, `convex`, `concave`, `sigmoid`, `hinge`, `cap`, each 1/6 *(prov.)* | monotone shape families |
| `DATA_RANGE_PERCENT` | `components.shapes` | $(1, 99)$ *(prov.)* | $Q_{01}$, $Q_{99}$ |
| `POWER_RANGE` | `components.shapes` | $(1.5, 4.0)$, log-uniform *(prov.)* | $p$ of `convex`, `concave` |
| `SIGMOID_CENTRE_RANGE` | `components.shapes` | $(0.2, 0.8)$ *(prov.)* | $m$ of `sigmoid` |
| `SIGMOID_WIDTH_RANGE` | `components.shapes` | $(0.03, 0.15)$, log-uniform *(prov.)* | $w$ of `sigmoid` |
| `HINGE_RANGE` | `components.shapes` | $(0.2, 0.7)$ *(prov.)* | $m$ of `hinge` |
| `CAP_RANGE` | `components.shapes` | $(0.3, 0.8)$ *(prov.)* | $m$ of `cap` |
| `VALLEY_TAU_RANGE` | `components.shapes` | $(5, 11)$, log-uniform *(prov.)* | $\tau$ |
| `VALLEY_ONSET_RANGE` | `components.shapes` | $(30, 45)$ *(prov.)* | $A_r$ |
| `VALLEY_POWER_RANGE` | `components.shapes` | $(1.5, 3.0)$ *(prov.)* | $q$ |
| `VALLEY_RISE_RANGE` | `components.shapes` | $(0.5, 1.5)$, log-uniform *(prov.)* | $\rho$ |
| `N_CANDIDATES` | `components.nonlin` | 50 *(prov.)* | candidates of the floor |
| `NU_MIN` | `components.nonlin` | 0.15 *(prov.)* | the non-linearity floor |
| `WIDE_PAIRS` | `components.inter` | 35 pairs | the pair list of `"wide"` |
| `FORM_PROBABILITIES` | `components.inter` | linear 0.4, threshold 0.3, hump 0.3 *(prov.)* | step B |
| `THRESHOLD_QUANTILE_RANGE` | `components.inter` | $(0.2, 0.8)$ *(prov.)* | $q$ of threshold and hump |
| `THRESHOLD_SLOPE_RANGE` | `components.inter` | $(2, 6)$, log-uniform *(prov.)* | $\kappa$ |
| `HUMP_WIDTH_RANGE` | `components.inter` | $(0.5, 1.5)$ *(prov.)* | $w$ of hump |
| `PRODUCT_PROBABILITY` | `components.inter` | 0.6 *(prov.)* | $P(\text{combination product})$ |

Constants of the procedure (in `benchmarks/wide_tuning.py`, not in the
package): the step-B margin 0.010 *(prov.)*; the R3 floor 1.25 *(prov.)*; the
share 95 % of R1–R3 (D-174); at most two passes (D-174).

**Tuning record** (filled by WIDE-T; one row per constant that moved):

| Pass | Constant | From | To | Failed check or criterion it repairs |
| --- | --- | --- | --- | --- |
| 1 | none (first measurement) | — | — | — |
| 2 | `WIDE_ACTIVITY` | 0.7 | 0.9 | R1 at every level, R2 at level 0 (D-216) |
| 2 | `WIDE_COEFFICIENT_RANGE` | $(0.15, 1.5)$ | $(0.5, 1.0)$ | R1 at every level, R2 and R3 at level 0 |
| 2 | `LEVEL_SCALE_RANGE` | $(0.5, 2.0)$ | $(0.5, 1.25)$ | R1 for `vehicle_brand`, `fuel` and `region` |
| 2 | `NU_MIN` | 0.25 | 0.15 | keeps worlds buildable at activity 0.9 (D-216) |

#### 14.2.11 Tuning, realism, registration (D-174)

The steps run in this order; no world of 4000–4019 or 10000–10999 is built
before step 5 (D-174; invariant 9). Every run below uses `seed` 0,
200,000 policies and `split("random", test_size=0.2)` unless stated, and
`--override world_structure=wide` (§14.3.8).

1. **Measure** (tuning worlds only, real builders):
   a. FR1 (§14.3.2) and the class ceilings on `dgp_seed` 0–99 at levels
      0–4 (`family_risk.py fr1`; `score_table.py run --ceilings-only`);
   b. the baselines of `score_table.py` on worlds 0–19 under `"narrow"` and
      `"wide"` at levels 0–4 and for the cell `L4T`; these give
      $S_\text{ref}(L, s)$ (§14.3.4);
   c. every level criterion as its tuning rule measures it on tuning
      worlds: §9 (levels 0–2; D-023, D-058), L3.1–L3.3 with the L3.3 rule of
      D-098, the drift criterion (§12.12, `drift_table.py`), the level-4
      chain L4.1–L4.3 (§13.12, `level4_tuning.py --candidates 7`, the
      level-4 preset, D-140) and `L4T`, the severity criteria (§10.10); the
      checks that are defined on 1,000,000 policies with
      `wide_tuning.py criteria`. Drift and level 4 are judged by their tuning
      rules (margins of at least 4 noise sd), not by the sign alone; the
      reading of every criterion is fixed in D-211;
   d. `corr_log_lambda_log_mu`, the largest condition number, the count of
      `WorldError`, the build time (`wide_tuning.py measure`, §14.2.12);
   e. the margin of the candidate rule on 0–199 (`wide_tuning.py margin`);
   f. the step-B rule (§14.2.6; `wide_tuning.py stepb`).
2. **Realism checks** (fixed here, before step 1 runs; `wide_tuning.py
   summary`). Over worlds $w$ = 0–99 at level $L$, with $R$ the reference
   sample of $w$. For a numeric feature $f$, $M_f$ = `World.main_effect(f,
   values)` on the distinct raw values of $f$ on $R$ in $[Q_{01}, Q_{99}]$
   (§14.2.3); for a categorical feature $v$, $M_v(l) = (s/\operatorname{sd}_R
   \eta)\sqrt{w_\text{lin}}\, d_{v,l}$ with $d$ = `lin.design_coefficients()`
   and $d_{v,0} = 0$. The relativity ratio is $\rho_f(w) = \exp(\max M_f -
   \min M_f)$; $\rho^\text{narrow}_f(L) = \max_w \rho_f(w)$ over the narrow
   worlds 0–99 at level $L$; $\lambda_\text{max}(w) = \max_R$
   `world.lambda_true(X_R)`.
   - **R1**: for each of the nine truth features $f$, $\rho_f(w) \le
     \rho^\text{narrow}_f(L)$ in at least 95 % of the wide worlds.
   - **R2**: $\lambda_\text{max}(w) \le \max_{w'} \lambda_\text{max}(w')$
     over the narrow worlds 0–99 at level $L$, in at least 95 % of the wide
     worlds.
   - **R3**: for each core feature, $\exp(P_{95} - P_5) \ge 1.25$
     *(prov.)* in at least 95 % of the wide worlds, with $P_{95}$, $P_5$ the
     95th and 5th percentiles (`numpy.percentile`, linear) of $M_f$ over the
     policies of $R$.

   R1 and R2 bound the upper side; an inactive feature has $\rho_f = 1$ by
   design (D-172), and the lower side of the core is R3. A failed check is
   repaired in the constants of §14.2.10 only; realism wins over FR1
   (D-174).
3. **Passes.** A pass is step 1 and step 2 with one set of constants. At most
   two passes over 0–99 in total. Between passes only
   constants of §14.2.10 change, and only to repair a failed level criterion
   or realism check. No constant is changed to move FR1 or FR2 after the
   first measurement (D-173).
4. **Exit.** A level that fails a criterion of step 1c or a check of step 2
   after the last pass is not a candidate level: `WIDE_LEVELS` loses it and
   its suite cells are narrow (§14.4). **No-go:** if levels 0 and 2 are not
   both candidate levels, the knob, `_V10_DEFAULTS`, the wide code of
   §14.2.2–§14.2.9 and card schema 5 are removed before rc1, and the suite
   uses narrow cells with the tracks of D-170 ("tracks only", D-174).
5. **Registration.** The lead writes one entry in `docs/decisions.md`
   (the next free number; its heading contains the word "registration" and
   its text names D-174) before any world of 4000–4019 or 10000–10999 exists. It
   holds the commit of the final constants, every value of §14.2.10, the
   outcome of the step-B rule, the candidate levels (the new `WIDE_LEVELS`),
   $S_\text{ref}(L, s)$ for both structures, the criteria of W2 and the
   consequences of a failure (§14.14). From this commit on the constants
   carry no *(prov.)*.
6. **Acceptance**: W1–W5 of §14.14 (W2 on 4000–4019 with `seed =
   dgp_seed`; W3 and W5 on 10000–10999). A level that fails W2 or W5 leaves
   `WIDE_LEVELS`; nothing is retuned.
7. **Snapshots.** Golden files of the wide family (`tests/golden/wide/`) are
   written after acceptance, for the accepted levels only.

#### 14.2.12 Measurements

Filled by package WIDE-T from the runs of steps 1–3 of §14.2.11
(`wide_tuning.py summary`); every
cell is "—" until then. Worlds 0–99, five levels, both structures, frequency,
severity and drift world.

| Level | Structure | Largest condition number (freq / sev / drift) | `WorldError` (of 100) | Candidate: share $c = 0$ / largest $c$ | Margin $\min \lvert \nu - \texttt{NU\_MIN} \rvert$ (0–199) | `corr_log_lambda_log_mu` P5 / median / P95 | Build time median (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | narrow | — | — | n/a | n/a | — | — |
| 0 | wide | — | — | — | — | — | — |
| 1 | narrow | — | — | n/a | n/a | — | — |
| 1 | wide | — | — | — | — | — | — |
| 2 | narrow | — | — | n/a | n/a | — | — |
| 2 | wide | — | — | — | — | — | — |
| 3 | narrow | — | — | n/a | n/a | — | — |
| 3 | wide | — | — | — | — | — | — |
| 4 | narrow | — | — | n/a | n/a | — | — |
| 4 | wide | — | — | — | — | — | — |

The largest condition number over all rows is the value D-177 records; it
must stay below `MAX_CONDITION` = $10^4$ (§5.4). The candidate margin must
exceed $10^{-6}$ (§14.2.13).

| Level | R1: features failing (share) | R2: share within | R3 `driver_age` / `bonus_malus` share | Criteria of step 1c | Pass | Candidate level |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | — | — | — | — | — | — |
| 1 | — | — | — | — | — | — |
| 2 | — | — | — | — | — | — |
| 3 | — | — | — | — | — | — |
| 4 | — | — | — | — | — | — |

| Step-B rule (level 2, worlds 0–9) | $A(\text{step A})$ | $A(\text{step A + B})$ | Difference | Step B adopted |
| --- | --- | --- | --- | --- |
| | — | — | — | — |

#### 14.2.13 Tests

| File | Tests |
| --- | --- |
| `tests/test_config.py` | knob position 30 and default `"narrow"` at levels 0–4; coercion of `numpy.str_`; the `TypeError` and `ValueError` messages of §14.2.1 with the closest-value hint; the cross-constraint with `interaction_order` 3; the level check with `WIDE_LEVELS` patched to `{0}`; `list_levels()` column and dtype |
| `tests/test_wide_lin.py` | draws of `lin/<f>/wide` (`("random", 2)` × 9, order); `uniform(0.0, 1.0)` equals the v0.4 double; core always active; inactive effects exactly `+0.0`; range of $\lvert b_j \rvert$; card round trip; validator refusals |
| `tests/test_wide_nonlin.py` | the six families and the valley on hand-made uniforms; class of every built shape on the 1001-point grid; candidate order and streams `c01` …; $\nu \ge$ `NU_MIN` of the accepted candidate; `WorldError` message with a patched `NU_MIN` = 1; severity reads candidate 0 only; drift copies the base; slow: margin $> 10^{-6}$ on 0–199 at level 1 |
| `tests/test_wide_inter.py` | `WIDE_PAIRS` (35, order, excluded pair); `pairs_wide` draws `("random", 35)` and prefix stability; youth term at index 2; `pairs` field and its validator; drift positions; under step B: forms, combination, youth monotone forms |
| `tests/test_wide_world.py` | crc32 collision test of every root and sub-name with `wide`, `pairs_wide`, `c01` … `c49`; the stream-spy order of §14.2.2 at levels 0–4; no wide stream under `"narrow"`; `World.from_dict(world.to_dict())` bit-identical for wide worlds 0–4; `make_task(..., overrides={"world_structure": "wide"})` at levels 0–4 |
| `tests/test_frozen.py` (against `tests/golden/frozen_major_1.json`, D-177), `tests/test_world.py` | unchanged: the narrow data (W1) |
| `tests/test_acceptance_wide.py` | slow, marker `wide`: W2, W3 and W5 (§14.14.2), run only with `--runslow --runwide` and the registration entry present |

### 14.3 Family-risk statistics and the mark

Decisions: D-173 (FR1, FR2, the rules R-FR1 and R-FR2), D-170 (reference rows
and the mark), D-174 (when they are measured). A reader of the generator code
can build any number of worlds of a level and learn from them. FR1 and FR2
measure what that buys on a cell; they decide the mark `family-informative`
of the cell (key `family_informative`, §14.3.6) and nothing else. They are no acceptance gate, and no
constant of §14.2.10 is tuned to them after their first measurement.

#### 14.3.1 Notation

- $\mathcal K_{L,s}$ = `resolve_knobs(L, {"world_structure": s})` for level $L$ and
  structure $s \in$ {`"narrow"`, `"wide"`}.
- $t(L, s, w)$ = `make_task(L, n_policies=200_000, dgp_seed=w, seed=0,
  overrides={"world_structure": s})`, with `(train, test) =
  task.split("random", test_size=0.2)`.
- The truth of world $w$ on rows with features $X$, start dates and
  exposures $e$: $\lambda_w$ = `build_world(knobs, w).lambda_period(X,
  start_date, e)` with `knobs` $= \mathcal K_{L,s}$, the value `Task` reports as `lambda_true` (§12.8); at
  levels 3–4 it includes the hc effects of world $w$ on the rows' codes.
- $\operatorname{Score}(\hat\lambda; \lambda, e)$ =
  `insbench.metrics.score(pred_rate, lambda_true, exposure)` (§8.2).
- Reserved worlds (§14.1, D-157): 1000–1019, 2000–2019, 3000–3019, 4000–4019,
  5000–5019, 10000–10999. Tuning worlds: 0–99 (0–199 for the margin of
  §14.2.11, step 1e).

#### 14.3.2 FR1, the zero-data family prior

**Common sample** of level $L$ and structure $s$: the rows of the test part of
$t(L, s, 0)$ (40,000 policies); at level 4 their clean features
(`task.clean_data(test)`, §13.8). Worlds $w_1, \dots, w_{N_\text{w}}$:
tuning $N_\text{w} = 100$ (0–99, §14.2.11 step 1a); confirmation
$N_\text{w} = 1000$ (10000–10999, W3 of §14.14, after registration). With $\ell_k = \log \lambda_{w_k}$ on the common
sample and $\Sigma = \sum_k \ell_k$ (summed in the order of $k$, float64):

$$
m_{-i} = \frac{\Sigma - \ell_i}{N_\text{w} - 1},
\qquad
c_i = \frac{\sum e\, \lambda_{w_i}}{\sum e\, \exp(m_{-i})},
\qquad
\hat\lambda_i = c_i \exp(m_{-i}),
\qquad
S_i = \operatorname{Score}(\hat\lambda_i; \lambda_{w_i}, e),
$$

$$
\mathrm{FR1}_{L,s} = \frac{1}{N_\text{w}} \sum_{i=1}^{N_\text{w}} \max(S_i, 0),
\qquad
\operatorname{median}_{L,s} = \operatorname{median}_i S_i,
\qquad
\operatorname{above}_{L,s} = \frac{1}{N_\text{w}} \#\{i : S_i > \operatorname{cap}(L, s)\},
$$

with $\operatorname{cap}(L, s) = S_\text{ref}(L, s) - 0.08$ (§14.3.4). $c_i$
balances the prior on the truth of world $w_i$, not on claims: FR1 has zero
data and the oracle level. The standard error of $\mathrm{FR1}$ at $N_\text{w} = 1000$
is about 0.0025 (D-174).

#### 14.3.3 FR2, the pair-conditional dictionary model

**Rows.** The published rows of one task, training part then test part: $X$,
exposure $e$, and on the training part the claim counts $y$. At level 4 the
rows are prepared by `insbench.baselines._defects` exactly as for
`PoissonGLM` (§13.9). $\tilde A$ = the columns of `additive_class_design(X)`
(§8.7) except `intercept`, on all rows.

**Pair list.** $P_s$ = `PAIRS` for `"narrow"`, `WIDE_PAIRS` for `"wide"`.

**Dictionary** (`build_dictionary`). Dictionary worlds $D$ = 20–99
*(prov.)*, term numbers `01` and `02` *(prov.)*, so $J = 2\lvert D\rvert = 160$ columns
per pair. For pair $p$, world $d \in D$ and term number $kk$: the term that
`build_inter` draws for $p$ at term number $kk$ in world $d$ (frequency,
`_draw_term` on $R_d$ = `Reference(*reference_sample(d, n_ref=50_000))`
*(prov.)*, under step B with the forms of `inter/term_<kk>/wide` of $d$),
and its unsigned, unweighted value $\tilde p = \operatorname{sat}((\text{product}
- \text{mean})/\text{sd})$ on the rows. With $V_p$ the $n \times J$ matrix
of these values on all $n$ rows:

$$
V_p \leftarrow (I - B B^{+}) V_p,\quad B = [\mathbf 1, \tilde A],
\qquad
V_p^\top V_p = \sum_k \theta_k q_k q_k^\top\ (\theta_1 \ge \theta_2 \ge \dots),
\qquad
D_p = \big[V_p q_k \sqrt{n/\theta_k}\big]_{k = 1, \dots, k_\text{dir}},
$$

with $B^{+}$ from `numpy.linalg.pinv(B.T @ B, rcond=1e-10, hermitian=True) @
B.T`, the eigenpairs from `numpy.linalg.eigh`, $k_\text{dir} = 10$ *(prov.)*
(D-173),
and the columns with $\theta_k \le 10^{-10} \theta_1$ *(prov.)* dropped.
Each column of $D_p$ has unit root mean square over the rows and is
orthogonal to $B$.

**Fit** (`family_dictionary`) on the training rows, with $\tilde A$ and
$D_p$ restricted to them:

$$
\eta = \log e + \beta_0 + \tilde A \beta + \sum_{p \in P} D_p \gamma_p,
\qquad
\beta_0 = \log\frac{\sum y}{\sum e}\ \text{(fixed)},
\qquad
(\hat\beta, \hat\gamma) = \arg\min\ -\ell(\beta, \gamma) + \tfrac{1}{2} \lVert \beta \rVert^2,
$$

$\ell$ the Poisson log-likelihood; ridge 1.0 *(prov.)* on $\beta$, none on
$\gamma$. Newton from zero with the Hessian plus $\operatorname{diag}(\text{penalty}
+ 10^{-9})$, at most 60 iterations, stop when $\max \lvert \text{step}
\rvert < 10^{-8}$; otherwise `RuntimeError("family dictionary: Newton did not
converge in 60 iterations")`. A step that increases the penalised objective
is halved, at most 30 times. At level 4 the missing indicators that the
defect rules of the baselines keep join $\tilde A$ in the fit, but not the
design $B$ on which the dictionary is residualised (D-211). **Pair selection**: $P = \emptyset$; repeated
`knobs.n_interactions` times (0 at levels 0–1, where the model is the ridge
additive GLM): fit; for every $p \in P_s \setminus P$, $u_p = D_p^\top (y -
\hat\mu)$ and $T_p = u_p^\top (D_p^\top \operatorname{diag}(\hat\mu) D_p)^{+}
u_p$; add the $p$ with the largest $T_p$ (ties: first in $P_s$); after the
last addition, fit again. **Prediction** on the test rows: $\hat\lambda =
\exp(\beta_0 + \tilde A \hat\beta + \sum_{p \in P} D_p \hat\gamma_p)$;
$S_\text{dict} = \operatorname{Score}(\hat\lambda; \lambda_\text{true}, e)$.

For a set $T$ of tasks:

$$
\mathrm{FR2}(T) = \frac{1}{\lvert T \rvert} \sum_{t \in T} \max\big(S_\text{dict}(t), 0\big) - S_\text{ref}(T).
$$

**Second line** (reported, decides nothing; a global PCA). On the FR1
common sample with worlds 0–99, $B$ the design of `additive_class_design`
($p_B$ columns): $r_k = \ell_k - P_B \ell_k$ (least squares weighted by $e$);
for world $i$, $U$ = the $k_\text{pca}$ leading right singular vectors of
the matrix of $r_k$, $k \ne i$; $C_{k_\text{pca}}(i)$ = the class ceiling
(§8.7, `kl_projection`) of $\lambda_{w_i}$ on the design $[B, U]$;

$$
\mathrm{FR2}^\text{PCA}_{L,s} = \max_{k_\text{pca} \in \{10, 20, 40, 80\}} \Big[\frac{1}{N_\text{w}} \sum_i C_{k_\text{pca}}(i) - (p_B + k_\text{pca}) \cdot 0.00025\Big]
$$

with 0.00025 *(prov.)* the cost per parameter; the best $k_\text{pca}$ is reported.

#### 14.3.4 `S_ref` and the rules

$$
S_\text{ref}(T) = \max_{b} \frac{1}{\lvert T \rvert} \sum_{t \in T} \max\big(S_b(t), 0\big),
$$

$b$ over the baselines of `score_table.COMPETITORS` that `score_table.py`
fits at level $L$ (`PoissonGLM`, `PoissonGAM`, `LightGBMPoisson`; also
`PoissonGLMM` at levels 3–4), fitted on the training part and scored on the
test part; at level 4 the entry `observed` (the published data, §13.9).
$S_\text{ref}(L, s) = S_\text{ref}(T_{L,s})$ with $T_{L,s}$ the tasks $t(L,
s, w)$, $w$ = 0–19 (D-173); measured in step 1b of §14.2.11 and recorded in
the registration entry.

| Rule | Unit | Holds when | Decides |
| --- | --- | --- | --- |
| R-FR1 | level $L$, structure $s$ | $\mathrm{FR1}_{L,s} \le S_\text{ref}(L, s) - 0.08$ (margin fixed by D-173), FR1 of the confirmation ($N_\text{w} = 1000$) | the mark |
| R-FR2 | cell | $\mathrm{FR2}(T_\text{cell}) \le -0.02$ (D-173) | the mark |

$T_\text{cell}$ is the set of the 8 open tasks of the cell (§14.4); $S_\text{dict}$
there is the Score of the reference row `family-dictionary`, and
$S_\text{ref}(T_\text{cell})$ comes from the rows `baseline-glm`,
`baseline-gam`, `baseline-lightgbm` and, at levels 3–4, `baseline-glmm`
(D-170). The tuning values ($\mathrm{FR1}$ with $N_\text{w} = 100$,
$\mathrm{FR2}(T_{L,s})$) are reported in §14.3.7.

No constant of the wide family can meet R-FR2: a dictionary of pair terms
learned from other worlds of the family recovers the pair structure that any
constant of §14.2.10 draws (D-173; in the prototype on wide worlds 0–9 at
level 2 the dictionary model with $k_\text{dir} = 10$ scored 0.903 against 0.877 for
`LightGBMPoisson` *(prov.)*). No constant was tuned to FR1 or FR2.

#### 14.3.5 Reference rows `family-prior` and `family-dictionary`

`leaderboard/baselines/run.py` (D-182) loads `benchmarks/family_risk.py` with
`importlib.util.spec_from_file_location` (`benchmarks` is not a package) and
calls, with `knobs = resolve_knobs(level, overrides)` and the overrides of the
cell (§14.4):

| Function | Signature | Returns |
| --- | --- | --- |
| `family_prior` | `family_prior(train: Dataset, test: Dataset, knobs: Knobs, worlds: Sequence[int] = range(0, 100)) -> FloatArray` | $\hat\lambda = c \exp(m)$ on the test rows, $m$ the mean over `worlds` of $\log \lambda_w$, $c = \sum_\text{train} y / \sum_\text{train} e \exp(m)$ (balanced on the training claims) |
| `build_dictionary` | `build_dictionary(X: pd.DataFrame, knobs: Knobs, worlds: Sequence[int] = range(20, 100), *, k: int = 10) -> Dictionary` | the $D_p$ of every pair of $P_s$ on the rows `X` (training then test) |
| `family_dictionary` | `family_dictionary(train: Dataset, test: Dataset, knobs: Knobs, dictionary: Dictionary) -> FloatArray` | $\hat\lambda$ of §14.3.3 on the test rows |

At level 4 both rows read the rows prepared as in §14.3.3. The default
`worlds` are *(prov.)*; a world of `RESERVED_WORLDS` raises the `ValueError`
of the guard of `score_table.py` (`"<worlds>: reserved worlds of v1.0
(4000-4019, 5000-5019, 10000-10999; D-157), used only by their registered
acceptance tests; tune on dgp_seed 0-99"`).

#### 14.3.6 The mark `family-informative`

| Field | Where | Type | Value |
| --- | --- | --- | --- |
| `cells.<label>.family_informative` | `leaderboard/rules/suite-2027.1.json` (D-170) | bool, `null` until set (shown as "mark pending", §14.8.4) | true iff R-FR1 fails for the level and structure of the cell, or R-FR2 fails for the cell |

- The cells `L4` and `L4T` use the FR1 of level 4 (§14.4).
- **When and by whom.** Set once by the lead with `family_risk.py mark
  --write` (§14.3.8), after W3 (§14.14) and after the reference rows of
  D-170 are scored on the open tasks (X6 of §14.14.3, after package BASE),
  before the leaderboard opens; never changed afterwards. Setting a value
  from `null` is not a change of the rules and takes no new rules version
  (§14.8.6): the mark changes no Score, ranking or quota.
- **Effect.** The site shows it next to the cell. It changes no ranking,
  track, eligibility, acceptance result or constant.
- Expected *(prov.)*: levels 1–4 marked, level 0 not (D-170).

#### 14.3.7 Results

Filled by WIDE-T (tuning, steps 1–3 of §14.2.11) and by the confirmation
run of W3 (§14.14); "—" until then.

| Level | Structure | Worlds | $N_\text{w}$ | FR1 | Median | Above cap | $S_\text{ref}$ | Cap | R-FR1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0–4 | narrow | 0–99 | 100 | — | — | — | — | — | — |
| 0–4 | wide | 0–99 | 100 | — | — | — | — | — | — |
| 0–4 | cell structure | 10000–10999 | 1000 | — | — | — | — | — | — |

| Level | Structure | Tasks | Mean $\max(S_\text{dict}, 0)$ | $S_\text{ref}$ | FR2 | R-FR2 | $\mathrm{FR2}^\text{PCA}$ (best $k_\text{pca}$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0–4 | wide | 0–19 | — | — | — | — | — |

| Cell | Level | Structure | R-FR1 | R-FR2 | `family_informative` |
| --- | --- | --- | --- | --- | --- |
| one row per cell of §14.4 | — | — | — | — | — |

#### 14.3.8 Tools

**`benchmarks/family_risk.py`** (new):

```bash
python benchmarks/family_risk.py fr1 fr1.jsonl --levels 0 1 2 3 4 --structure wide --first 0 --last 99 --workers 4
python benchmarks/family_risk.py fr2 fr2.jsonl --levels 0 1 2 3 4 --structure wide --first 0 --last 19 --workers 2 [--pca]
python benchmarks/family_risk.py summary fr1.jsonl fr2.jsonl --scores scores_wide.jsonl scores_narrow.jsonl
python benchmarks/family_risk.py confirm confirm.jsonl --registered D-NNN --workers 4
python benchmarks/family_risk.py mark --confirm confirm.jsonl --scores scores_0_19.jsonl --rows rows.jsonl \
    --registered D-NNN --rules leaderboard/rules/suite-2027.1.json [--write]
```

| Command | Output (one JSON object per line) |
| --- | --- |
| `fr1` | per world `{"kind": "world", "level", "structure", "dgp_seed", "score", "balance"}`; per level `{"kind": "fr1", "level", "structure", "first", "last", "n", "fr1", "median"}` |
| `fr2` | per task `{"kind": "task", "level", "structure", "dgp_seed", "score_dict", "pairs", "k", "dictionary_worlds", "seconds"}`; with `--pca` per level `{"kind": "pca", "level", "structure", "k", "mean_ceiling", "fr2_pca"}` |
| `summary` | prints the tables of §14.3.7 from `fr1`, `fr2` and one or more `score_table.py` files of the same tasks, and the table of $S_\text{ref}(L, s)$ with `L4T`; writes nothing |
| `confirm` | W3 and W5 on worlds 10000–10999, the one command allowed on them: for every level 0–4 and the structure of its cells (§14.4), the `fr1` lines with $N_\text{w} = 1000$; for every level of `WIDE_LEVELS`, `{"kind": "world_error", "level", "structure", "count", "dgp_seeds"}` |
| `mark` | $S_\text{ref}(L, s)$ from `--scores` (the `score_table.py` file of the tuning tasks 0–19, both structures), R-FR1 from `--confirm`, R-FR2 from `--rows` (the scored reference rows of the open tasks, D-170); prints `{"<label>": bool}`; with `--write` sets `cells.<label>.family_informative` in the rules file |

Refusals (`ValueError`, exit status 2): `fr1` and `fr2` with a world outside
0–99 (reserved worlds with the message of the guard of `score_table.py`) or
with a task world among the dictionary worlds; `confirm` and `mark` unless
`docs/decisions.md` has an entry `## D-NNN` for the given number, with
$NNN \ge 210$, a heading that contains the word "registration" or
"registered" and a section that mentions D-174 (`f"{command} needs the registration entry {number} in docs/decisions.md
(spec §14.2.11, step 5)"`); `mark --write` when a cell already has a value
other than `null` (`f"family_informative is set once; cell {label!r} already has it"`).
Exit status 1 means that some jobs failed; the finished lines are kept, and
the same command computes only what is missing.

**`benchmarks/wide_tuning.py`** (new):

```bash
python benchmarks/wide_tuning.py measure measure.jsonl --levels 0 1 2 3 4 --first 0 --last 99 --workers 4
python benchmarks/wide_tuning.py margin margin.jsonl --first 0 --last 199 --workers 4
python benchmarks/wide_tuning.py stepb stepb.jsonl --first 0 --last 9 --workers 2
python benchmarks/wide_tuning.py criteria criteria.jsonl --levels 0 1 2 3 4 --first 0 --last 19
python benchmarks/wide_tuning.py forms score_table run forms_models.jsonl --levels 2 --override world_structure=wide
python benchmarks/wide_tuning.py summary measure.jsonl margin.jsonl stepb.jsonl --scores ... --drift ... \
    --level4 ... --criteria ... [--forms-scores ... --forms-drift ... --forms-level4 ... --forms-criteria ...]
```

| Command | Output |
| --- | --- |
| `measure` | per (level, structure, world): `{"level", "structure", "dgp_seed", "seconds", "world_error", "condition": {"frequency", "severity", "drift"}, "candidate", "nonlinear_share", "corr_log_lambda_log_mu", "lambda_max", "relativity": {feature: rho}, "core_range": {"driver_age", "bonus_malus"}}`; `world_error` is the message or null; `corr_log_lambda_log_mu` the Pearson correlation of $\log \lambda_\text{true}$ and $\log \mu_\text{true}$ over $R$ |
| `margin` | per world at level 1, wide: `{"dgp_seed", "shares", "candidate", "margin"}`, `shares` the $\nu(c)$ of every candidate tried, `margin` $= \min_c \lvert \nu(c) - \texttt{NU\_MIN} \rvert$ |
| `stepb` | per (world, variant `"A"` or `"A+B"`): `{"dgp_seed", "variant", "score_dict", "score_lightgbm"}`; the variant `"A+B"` sets `_WIDE_FORMS` in its own process |
| `criteria` | per (level, structure, world): the criteria that are defined on 1,000,000 policies (D-211) |
| `forms` | runs one of the level tools, `family_risk.py` or a mode of this tool with `_WIDE_FORMS` set in every process; the name of the output file must start with `forms_` |
| `summary` | prints the tables of §14.2.12, the verdicts of R1–R3 per level, every criterion of step 1c, the step-B rule, the candidate levels and the no-go rule; writes nothing. A verdict needs every line of its protocol; `--partial` is for rehearsals |

`measure`, `criteria` and `stepb` refuse worlds outside 0–99, `margin`
outside 0–199 (`ValueError`, exit status 2; reserved worlds with the message
of the guard of `score_table.py`). Every line of `family_risk.py` and
`wide_tuning.py` also holds `version`, `forms` (step B on or off) and
`constants`, a 12-digit digest of the constants of §14.2.10; extending a file
that was computed with other values is refused. The lines of the level tools
hold no digest, so every pass writes into its own directory.

**`--override KEY=VALUE`** (repeatable) on `score_table.py`, `drift_table.py`,
`level4_tuning.py`, `learning_curves.py` and `realism.py`: `KEY` in
`KNOB_NAMES`, `VALUE` parsed as JSON, else taken as a string; passed to
`make_task(..., overrides=...)`; every output row gains `"overrides"`. The
worlds of `score_table.RESERVED_WORLDS` stay refused as worlds and as seeds,
with or without `--override` (exit status 2); with `--override` the
acceptance worlds 1000–1019, 2000–2019 and 3000–3019 are refused as well. Without `--override` the tools
are unchanged.

#### 14.3.9 Tests

| File | Tests |
| --- | --- |
| `tests/test_family_risk.py` | FR1 on a hand-made $3 \times n$ matrix of $\lambda$ against the closed form; $\sum e \hat\lambda_i = \sum e \lambda_{w_i}$; $D_p$ columns of unit RMS and orthogonal to $[\mathbf 1, \tilde A]$; the pair selection picks a planted pair; `family_prior` and `family_dictionary` on `make_task(2, n_policies=5_000, dgp_seed=0)` with worlds 1–4 (finite, positive, one value per test row); every refusal of §14.3.8, with the messages |
| `tests/test_acceptance_wide.py` | slow, marker `wide`: W2 (§14.2.13), and W3 and W5 through the functions of `family_risk.py confirm`, only with `--runslow --runwide` and the registration entry present |

### 14.4 Suite: composition and definition

Decisions: D-158 (composition), D-157 (seed blocks), D-160 and D-161
(owner: sample streams and `start_date`), D-174 (cell overrides), D-175
(provisional names). A *suite* is a frozen list of tasks. A *cell* is one
(level preset, cell overrides, split kind) triple; a *task* is one world of
a cell: one `dgp_seed`, one sample seed, one split of one size. An *open*
task publishes its seeds, its truth and its test labels; a *hidden* task
publishes the training part and the unlabelled test part only, and its
seeds derive from the master key $K$ (§14.5). The *published id* is the
`policy_id` that a participant sees.

**Cells of `suite-2027.1`** (D-158). Every cell has the test share
`"0.2"`, 200 000 policies and the three targets `frequency`, `severity`,
`pure_premium`; $c$ is the cell index used by the open seeds.

| Cell | $c$ | Level | Split kind | Overrides | Open | Hidden |
| --- | --- | --- | --- | --- | --- | --- |
| `L0` | 0 | 0 | `"random"` | $O_0$ | 8 | 12 |
| `L1` | 1 | 1 | `"random"` | $O_1$ | 8 | 12 |
| `L2` | 2 | 2 | `"random"` | $O_2$ | 8 | 12 |
| `L3` | 3 | 3 | `"random"` | $O_3$ | 8 | 12 |
| `L4` | 4 | 4 | `"random"` | $O_4$ | 8 | 12 |
| `L4T` | 5 | 4 | `"out_of_time"` | $O_4$ | 8 | 12 |

$O_L$ = `{"world_structure": "wide"}` if level $L$ is in `WIDE_LEVELS`
(the set fixed by the registration entry of D-174, §14.2) and `{}`
otherwise; `L4` and `L4T` share the decision of level 4. Under the no-go
rule of D-174 the knob does not exist and every $O_L$ is `{}`. 120 tasks:
48 open, 72 hidden.

- **One task = one world = one sample = one split.** No `dgp_seed` and no
  sample seed occurs in two tasks of a suite, open or hidden. `L4` and
  `L4T` are different worlds, not two splits of one task.
- **Knobs are identical within a cell:** the resolved knobs of a task are
  `resolve_knobs(level, overrides)` of its cell (D-158); no per-world knob.
  Every per-world structural choice comes from a world stream (§14.2).
- **Sizes.** $n$ = 200 000 policies; the test part has
  $\lfloor 0.2 n + 1/2 \rfloor$ = 40 000 policies (§3.1), the training part
  160 000 policies; at level 4 the training part also holds the copies of
  its policies, about $0.01 \times 160\,000$ = 1 600 (`duplicate_rate` of
  the preset, §13.7), and the test part holds originals only (D-130).
- **Splits.** `Task.split(kind, float(test_size))` of §3.1 and §12.9
  (`test_size` is stored as the decimal string `"0.2"` and converted by
  `float` only at this call).
- **Targets.** Every task has claims with amounts, so every task is scored
  on the three targets (§14.8).

**Task labels.** `<cell>-<O|H><ww>`: the cell label, `O` for open or `H`
for hidden, and the world number $w$ with two digits, `01`–`08` for open and
`01`–`12` for hidden tasks; for example `L2-O03`, `L4T-H11`. The world
label is the part after the hyphen (`O03`, `H11`). Every label matches
`^[A-Z][A-Z0-9]{0,7}-[OH][0-9]{2}$`, which is inside the file-name rule of
the submission format (§14.7). The tasks of a definition are listed in cell
order, open before hidden, by world number.

**Seeds of open tasks** (D-157). For cell index $c$ and world $w = 1, \dots,
8$:

$$
\texttt{dgp\_seed} = 27\,100\,000 + 1000\,c + w, \qquad \texttt{seed} = \texttt{dgp\_seed} + 500 .
$$

| Cell | `dgp_seed` | `seed` |
| --- | --- | --- |
| `L0` | 27100001 – 27100008 | 27100501 – 27100508 |
| `L1` | 27101001 – 27101008 | 27101501 – 27101508 |
| `L2` | 27102001 – 27102008 | 27102501 – 27102508 |
| `L3` | 27103001 – 27103008 | 27103501 – 27103508 |
| `L4` | 27104001 – 27104008 | 27104501 – 27104508 |
| `L4T` | 27105001 – 27105008 | 27105501 – 27105508 |

- 96 distinct values inside the block 27 100 000–27 199 999 reserved for
  `suite-2027.1` (D-157); none in another reserved range. The block is
  never used for tuning or probes (as D-023).
- An open task is `make_task(level, n_policies=200_000, dgp_seed=...,
  seed=..., overrides=O)` with plain integer seeds; it has plain sample
  streams and generator ids, so this one public call reproduces it, for
  example `make_task(2, n_policies=200_000, dgp_seed=27102003,
  seed=27102503).split("random", 0.2)` (with $O_2$ = `{}`).
- If the world of an open task raises `WorldError`, the task takes
  $w = 9, 10, \dots$ (the first that builds) with the same label; the
  package DATA does this once, before the open manifest is written, and the
  definition records the final seeds. No build, verification or scoring
  searches: they read the seeds from the definition.

#### 14.4.1 `definition.json` (schema `insbench.suite.definition/1`)

One file per suite, `insbench/suite/data/<suite>/definition.json`, package
data. Written as `json.dumps(doc, indent=1, sort_keys=True,
ensure_ascii=True, allow_nan=False) + "\n"`, UTF-8, LF. Example (two tasks
shown):

```json
{
 "build": 1,
 "cells": [
  {"cell": "L0", "index": 0, "level": 0, "n_hidden": 12, "n_open": 8,
   "overrides": {}, "split": "random"}
 ],
 "generator": "1.0.0",
 "key_commitment": "<64 lower-case hex> | null",
 "knob_names": ["target_freq", "signal_strength", "...", "world_structure"],
 "n_policies": 200000,
 "practice": false,
 "sample_streams": {"hidden": "hmac-sha256-v1", "open": "plain"},
 "schema": "insbench.suite.definition/1",
 "suite": "suite-2027.1",
 "targets": ["frequency", "severity", "pure_premium"],
 "tasks": [
  {"cell": "L0", "dgp_seed": 27100001, "seed": 27100501, "task": "L0-O01",
   "visibility": "open", "world": "O01"},
  {"cell": "L0", "descriptor_sha256": "<64 lower-case hex>", "task": "L0-H01",
   "visibility": "hidden", "world": "H01"}
 ],
 "test_size": "0.2"
}
```

| Field | Type | Content and rule |
| --- | --- | --- |
| `schema` | str | exactly `"insbench.suite.definition/1"`; any other value is refused |
| `suite` | str | the suite name, `^suite-[a-z0-9][a-z0-9.]*$`, equal to the directory name; it is a field of $F$ (§14.5), so it is printable ASCII |
| `practice` | bool | `true` for `suite-practice` and `suite-tiny`, `false` otherwise; decides the key rules of §14.5 |
| `n_policies` | int | policies per task: 200 000 (`suite-2027.1`, `suite-practice`), 2 000 (`suite-tiny`) |
| `test_size` | str | the test share as a decimal literal, `"0.2"`; enters the descriptor as this string (§14.5) and `Task.split` as `float(test_size)` |
| `targets` | list of str | `["frequency", "severity", "pure_premium"]` |
| `knob_names` | list of str | the knobs bound into `knobs_sha256` (§14.5), distinct, in `KNOB_NAMES` order. `suite-2027.1`: `KNOB_NAMES` of insbench 1.0.0 (29 names, plus `world_structure` if the knob exists at 1.0.0). Practice suites: the 29 names of insbench 0.4 (§13.1), so that their descriptors do not depend on the outcome of D-174 |
| `build` | int | 1. A deliberate rebuild of a suite would change it and with it every hidden seed (D-159); in 1.x it is never changed for `suite-2027.1` |
| `generator` | str | the declared insbench version of the builder, `"1.0.0"` for all three suites; a field of the descriptor (D-159) |
| `key_commitment` | str or null | $F(K, \texttt{"insbench.suite.v1"}, \texttt{"commitment"}, \text{suite})$ in lower-case hex (§14.5); for the practice suites the commitment of the practice key; for `suite-2027.1` `null` until the pull request "suite-2027.1 key commitment" (D-164) |
| `sample_streams` | object | exactly `{"hidden": "hmac-sha256-v1", "open": "plain"}` in schema 1 (D-160, owner: O5); a task's value is the one of its visibility |
| `cells` | list | one object per cell, in index order: `cell` (label, `^[A-Z][A-Z0-9]{0,7}$`), `index` ($c$, 0, 1, …), `level` (int), `split` (`"random"` or `"out_of_time"`), `overrides` (object: knob → value, keys in `knob_names`; values as `make_task` accepts them), `n_open`, `n_hidden` (int ≥ 0) |
| `tasks` | list | one object per task in the order above: `task`, `cell`, `world`, `visibility` (`"open"` or `"hidden"`); an open task adds `dgp_seed` and `seed` (JSON integers, in $[0, 2^{53})$); a hidden task adds `descriptor_sha256` (64 lower-case hex, the SHA-256 of its descriptor, §14.5) and has no seed field |

Validation (`insbench/suite/_definition.py`, at load time; every failure is
`ValueError("definition of <suite>: <problem>")`, never a key or a value
of a hidden task): the schema string; no unknown or missing top-level key;
the suite name matches its directory; cell labels unique, `index` equal to
the position; per cell exactly `n_open` open and `n_hidden` hidden tasks
with worlds `O01`… and `H01`…; task labels unique and equal to
`<cell>-<world>`; open tasks carry both seeds and no `descriptor_sha256`,
hidden tasks the reverse; no seed value occurs twice in the suite
(`dgp_seed` and `seed` values together); every open seed lies in the
suite's own block of D-157 (`_definition.OPEN_SEED_BLOCKS` =
`{"suite-2027.1": (27_100_000, 27_199_999), "suite-practice":
(27_900_000, 27_949_999), "suite-tiny": (27_950_000, 27_999_999)}`, bounds
included; a suite without an entry has no open task); `overrides` keys are in
`knob_names`; `knob_names` has no repeated name; `sample_streams` as above;
`practice` is `true` iff `key_commitment` is the commitment of the practice
key for this suite name. Whether every name of `knob_names` is a knob of the
running insbench is checked when a task is built, verified or scored, not
at load (`SuiteMismatch("descriptor")`, §14.5), so that `list` and `get_suite`
work on any version.

**Python** (`insbench.suite`, provisional, D-175). Frozen dataclasses with
read-only mappings; equality by fields.

```python
@dataclass(frozen=True)
class TaskSpec:
    suite: str
    task: str                            # "L2-H03"
    cell: str                            # "L2"
    world: str                           # "H03"
    visibility: str                      # "open" | "hidden"
    level: int
    split_kind: str                      # "random" | "out_of_time"
    test_size: str                       # "0.2"
    n_policies: int
    overrides: Mapping[str, object]      # the cell's overrides, read-only
    targets: tuple[str, ...]
    sample_streams: str                  # "plain" | "hmac-sha256-v1"
    knob_names: tuple[str, ...]
    build: int
    generator: str
    dgp_seed: int | None                 # open tasks only
    seed: int | None                     # open tasks only
    descriptor_sha256: str | None        # hidden tasks only: the recorded value
    def knobs(self) -> dict[str, object]           # resolve_knobs(level, overrides), restricted to knob_names
    def descriptor(self) -> dict[str, object]      # §14.5, from the running code and the recorded build, generator

@dataclass(frozen=True)
class SuiteDefinition:
    suite: str
    practice: bool
    n_policies: int
    test_size: str
    targets: tuple[str, ...]
    knob_names: tuple[str, ...]
    build: int
    generator: str
    key_commitment: str | None
    cells: tuple[str, ...]               # cell labels in index order
    tasks: tuple[TaskSpec, ...]          # in definition order
    def task(self, label: str) -> TaskSpec
    def select(self, *, cell: str | None = None,
               visibility: str | None = None) -> tuple[TaskSpec, ...]

def list_suites() -> tuple[str, ...]                     # ("suite-2027.1", "suite-practice", "suite-tiny")
def get_suite(name: str = "suite-2027.1") -> SuiteDefinition
def open_task(task: str, *, suite: str = "suite-2027.1") -> Task
```

- `list_suites` returns the names of the directories of
  `insbench/suite/data/` that hold a `definition.json`, sorted.
- `get_suite` reads the package data (`importlib.resources`); an unknown
  name raises `ValueError("unknown suite 'suite-2027'; available:
  'suite-2027.1', 'suite-practice', 'suite-tiny' (did you mean
  'suite-2027.1'?)")`, the closest name by
  `difflib.SequenceMatcher(None, name, candidate).ratio()` as in §13.1.
- `SuiteDefinition.task` raises `ValueError("unknown task 'L2-H13' in
  suite-2027.1")`; `select` filters by equality, `None` meaning any value;
  another `visibility` than `"open"`, `"hidden"` or `None` raises
  `ValueError`.
- `TaskSpec.knobs()` raises `SuiteMismatch(task, "descriptor")` (§14.6)
  when a name of `knob_names` is not in the running `KNOB_NAMES`.
- `open_task(label, suite=...)` returns `make_task(level,
  n_policies=n_policies, dgp_seed=dgp_seed, seed=seed,
  overrides=dict(overrides))` for an open task; a hidden task raises
  `ValueError("task L2-H03 is hidden: its seeds are not published")`.

**Practice suites** (D-158). Defined like `suite-2027.1` and built by the
same code, for tests, rehearsals and the practice leaderboard. They use the
public practice key `000102…1f` (§14.5) and carry `"practice": true`.

| | `suite-practice` | `suite-tiny` |
| --- | --- | --- |
| cells | the six cells of the table above, every `overrides` `{}`, so that they do not depend on D-174 | the same |
| tasks per cell | `O01` and `H01` (12 tasks) | the same |
| `n_policies`, `test_size` | 200 000, `"0.2"` | 2 000, `"0.2"` (400 test policies) |
| open seeds (D-157) | `dgp_seed` = 27 900 000 + 1000 $c$ + 1, `seed` = `dgp_seed` + 500 | 27 950 000 + 1000 $c$ + 1, + 500 |
| `knob_names` | the 29 names of §13.1 | the same |
| `build`, `generator` | 1, `"1.0.0"` | the same |
| `key_commitment` | `28edc3e966301270f64d663c6cb1890bbdf5977fc72462ee3725b5d90133e154` | `655d74962af6584f160e87ea3ec08dcb1b685a2862253d94caa3bac3dda5c0ef` |
| used by | the slow suite, `suite-open.yml`, the practice round (§14.9) | the fast suite (9.8 s and 0.70 GB for one build) |

- The practice key is refused for every suite with `"practice": false`, and
  every other key is refused for a suite with `"practice": true` (§14.5).
- The version check of `build` (§14.6) does not apply to practice suites:
  they are built at every version, `1.0.0.dev0` included; their recorded
  `generator` is a field of the descriptor only.
- The `"complete"` status of a committed practice manifest does not stop a
  rebuild of a practice suite (§14.6).

**Resolution** (D-158; all *(prov.)* until the baseline run). For two
entries A and B and the $W$ hidden worlds of a cell, $d_w = S_A(w) -
S_B(w)$; the 95 % half-width of the paired mean difference is

$$
h = t_{0.975,\,W-1}\,\frac{\operatorname{sd}(d)}{\sqrt W}, \qquad t_{0.975,\,11} = 2.201 \ \ (W = 12).
$$

| Comparison | $h$ over the 12 hidden worlds of a cell |
| --- | --- |
| related models (same class), levels 2–4, paired | 0.006–0.009 *(prov.)* |
| models of different classes (for example GLM against GAM at level 1; hc against flat models), paired | 0.02–0.035 *(prov.)* |
| two printed cell means, unpaired | 0.003–0.04 *(prov.)* |

The statement "a per-cell mean resolves 0.009" holds for the first row
only. The baseline run (D-182) measures $\operatorname{sd}(d)$ per
pair of reference entries on the 8 open worlds of each cell and writes it to
`docs/results/suite-2027.1-open.md`; the package CLOSE replaces the three
ranges by the measured values here. The choice 12 + 8 rests on cost and the
size of the open table, not on resolution (the alternative 16 + 4 gives
$h$ = 0.0072 at $\operatorname{sd}(d)$ = 0.0135 and 1.75 GB of hidden
files).

**Tests** (package SUITE-A, `tests/suite/test_definition.py`; package
DATA, `tests/suite/test_suite_2027_1.py`):

- every definition in package data loads and validates; `list_suites()` is
  the three names; each validation rule above has a failing example;
- `suite-2027.1`: 6 cells, 120 tasks, 48 open and 72 hidden, unique labels,
  open seeds equal to the formula of D-157 (or the recorded replacements),
  no seed in another reserved range, overrides equal to $O_L$ of the
  registered `WIDE_LEVELS`, `generator` `"1.0.0"`, `build` 1;
- practice suites: 12 tasks each, the seeds and commitments of the table,
  every `overrides` `{}`;
- `open_task` equals `make_task` with the recorded arguments
  (`Task.data` equal) on `suite-tiny`; a hidden label raises.

### 14.5 Hidden seeds: derivation, sample secrecy and the key

Decisions: D-159 (derivation), D-160 (owner: keyed sample streams and the
amendment of invariant 2, O5), D-165 (key purposes, rotation, retirement),
D-186 (owner: key custody, O4), D-164 (build gating). All hidden seeds
derive from one 256-bit master key $K$ per suite; the truth of a hidden
task is never stored (D-162, §14.6). Code: `insbench/suite/_keys.py`
(package SUITE-A) and `KeyedSeed` in `insbench/rng.py` (package KEYED).

#### 14.5.1 Primitives

- $F(\kappa, f_1, \dots, f_k) = \text{HMAC-SHA-256}(\kappa,\ f_1 \,\|\,
  \texttt{0x1F} \,\|\, f_2 \,\|\, \dots \,\|\, \texttt{0x1F} \,\|\, f_k)$,
  32 bytes: `hmac.digest(key, b"\x1f".join(f.encode("ascii") for f in
  fields), "sha256")`. Every field is a non-empty string of characters
  0x21–0x7E, so 0x1F never occurs inside a field and the encoding is
  injective; another field raises `ValueError("a derivation field must be
  non-empty printable ASCII without spaces")` (no value in the text). The
  first field is always `"insbench.suite.v1"` (`_keys.SUITE_TAG`), the
  second the purpose. Name in code: `_keys.mac(key, *fields) -> bytes`.
- $u_{128}(d)$ = `int.from_bytes(d[:16], "big")`, in $[0, 2^{128})$, the
  seed range of §2 (`rng.MAX_SEED`).
- $\operatorname{canon}(x)$ = `json.dumps(x, sort_keys=True,
  separators=(",", ":"), ensure_ascii=True, allow_nan=False)` as ASCII
  bytes (`_keys.canonical_json`).
- Hexadecimal output is always lower case.

#### 14.5.2 Descriptor

The *descriptor* of a task binds everything that determines its data
(D-159):

| Key | Value |
| --- | --- |
| `build` | the definition's `build` (int, 1) |
| `generator` | the definition's `generator` (str, `"1.0.0"`), the recorded value, not the running version |
| `knobs_sha256` | SHA-256 hex of $\operatorname{canon}$(`TaskSpec.knobs()`): `resolve_knobs(level, overrides).to_dict()` restricted to the names of `knob_names` |
| `level` | int |
| `n_policies` | int |
| `sample_streams` | `"hmac-sha256-v1"` for a hidden task, `"plain"` for an open one |
| `split` | `{"kind": split kind, "test_size": test_size}` with `test_size` the decimal string |
| `suite` | the suite name |
| `task` | the task label |

`descriptor_sha256` = SHA-256 hex of $\operatorname{canon}$(descriptor).
The definition records it for every hidden task (§14.4); $T$ is derived
from the **recorded** value, never from one recomputed by the running code,
so a knob added in 1.x does not move a hidden seed.

**Descriptor check** (`_keys.check_descriptor(spec)`), before $T$ of a
hidden task is used, at build, verification, `truth` and scoring. It
raises `SuiteMismatch(task, "descriptor")` (§14.6) unless:

1. every name of `knob_names` is in the running `KNOB_NAMES`;
2. every knob of the running `KNOB_NAMES` outside `knob_names` has in
   `resolve_knobs(level, overrides)` its value in `resolve_knobs(level)`
   (its preset default);
3. SHA-256 hex of $\operatorname{canon}$(`spec.descriptor()`) equals the
   recorded `descriptor_sha256`.

#### 14.5.3 Derivation

```text
T          = F(K, "insbench.suite.v1", "task", suite, task, descriptor_sha256)
dgp_seed_a = u128(F(T, "insbench.suite.v1", "dgp_seed", str(a)))      a = 0, 1, ..., 15
seed       = u128(F(T, "insbench.suite.v1", "seed", "0"))
order_j    = F(T, "insbench.suite.v1", "order", str(j))                j = 0, ..., ceil(n / 4) - 1
key_commitment  = hex F(K, "insbench.suite.v1", "commitment", suite)
task_commitment = hex F(T, "insbench.suite.v1", "commitment")
K_mac      = F(K, "insbench.suite.v1", "ledger-mac", suite)            (D-169, §14.9)
```

`str(a)` and `str(j)` are decimal without sign or leading zeros.

- **`world_attempt`.** `build` sets `dgp_seed` = $\text{dgp\_seed}_a$ for
  the smallest $a \in \{0, \dots, 15\}$ for which `make_task(level,
  n_policies=n, dgp_seed=dgp_seed_a, seed=KeyedSeed(seed),
  overrides=overrides)` raises no `WorldError`, and writes $a$ to the
  manifest as `world_attempt` (§14.6). If all 16 raise, the task fails with
  `RuntimeError("task L2-H03: no world builds in 16 attempts")` (no seed in
  the text). Verification, `truth` and scoring never search: they read $a$
  from the manifest; a `WorldError` at the recorded $a$ is
  `SuiteMismatch(task, "descriptor")`. `world_attempt` says only that the
  earlier candidates raised.
- `seed` does not depend on $a$. `seed` and `dgp_seed` are outputs of a PRF
  under different purposes: no relation between them, across tasks or
  across cells.
- **Purposes**, closed lists in `_keys.py` with a test (D-165):
  `KEY_PURPOSES = ("task", "commitment", "ledger-mac")` for $K$;
  `TASK_KEY_PURPOSES = ("dgp_seed", "seed", "order", "commitment")` for
  $T$. Nothing else is derived from either key. The practice key is never
  an input of a non-practice suite; the key of a suite is never an input of
  another suite.
- Functions of `_keys.py`:

```python
SUITE_TAG: Final = "insbench.suite.v1"
KEY_PURPOSES: Final = ("task", "commitment", "ledger-mac")
TASK_KEY_PURPOSES: Final = ("dgp_seed", "seed", "order", "commitment")
MAX_WORLD_ATTEMPTS: Final = 16
PRACTICE_KEY: Final = bytes(range(32))           # 000102...1f, public

def mac(key: bytes, *fields: str) -> bytes                                # F
def u128(digest: bytes) -> int
def canonical_json(value: object) -> bytes
def check_descriptor(spec: TaskSpec) -> None                              # raises SuiteMismatch("descriptor")
def task_key(key: bytes, spec: TaskSpec) -> bytes                         # T, from the recorded descriptor_sha256
def world_seed(task_key: bytes, attempt: int) -> int                      # dgp_seed_a
def sample_seed(task_key: bytes) -> int                                   # seed
def relabelling(task_key: bytes, n: int) -> NDArray[np.int64]             # published_id, below
def key_commitment(key: bytes, suite: str) -> str
def task_commitment(task_key: bytes) -> str
def ledger_key(key: bytes, suite: str) -> bytes                           # K_mac
def parse_key(text: str) -> bytes
def read_key(*, key_file: str | os.PathLike[str] | None = None, key_env: str | None = None) -> bytes
def check_key(key: bytes, definition: SuiteDefinition) -> None
def generate_key() -> bytes                                               # secrets.token_bytes(32)
def write_key(path: str | os.PathLike[str], key: bytes) -> None           # O_EXCL, mode 0600
```

#### 14.5.4 Relabelling and claim renumbering (D-160: always, for hidden tasks)

- Concatenate `order_0`, `order_1`, … and read the bytes as consecutive
  big-endian unsigned 64-bit integers $k_0, \dots, k_{n-1}$ (four per
  block; the unused rest of the last block is ignored).
- The policy with generator id $i + 1$ ($i = 0, \dots, n - 1$) gets the
  **published id**

  $$
  \pi(i + 1) = 1 + \#\{\, j : k_j < k_i \ \text{or}\ (k_j = k_i \text{ and } j < i) \,\},
  $$

  1 + its rank, ties by index (a tie among 200 000 keys has probability
  about $n^2/2^{65} \approx 10^{-9}$). `relabelling(T, n)` returns
  `published_id` with `published_id[i]` $= \pi(i + 1)$, a permutation of
  $1, \dots, n$ as int64; it covers every policy of the task, both parts.
- **Rows** of every published policy file are in ascending published id;
  the order is frozen (submissions are aligned by position, §14.7).
- **Copies** (level 4, training part only, D-130): the copy of policy
  $i$ has the id `COPY_ID_OFFSET` $+ \pi(i)$ = $10^9 + \pi(i)$ and is the row
  right after its original.
- **Claims**: in each published claims file the `policy_id` is the
  published id; rows are sorted by (published policy id, `claim_date`,
  original `claim_id`), and `claim_id` is renumbered $1, \dots, m$ in that
  order, $m$ the number of rows of the file. The training claims file
  therefore no longer reveals the number of test claims (the generator's
  `claim_id` is global over the task).
- Open tasks are not relabelled: generator ids, native order and generator
  claim ids, so that they equal `make_task` (§14.4).

#### 14.5.5 Keyed sample streams (D-160, owner-approved: O5)

In force for every hidden task of `suite-2027.1`, `suite-practice` and
`suite-tiny` (`sample_streams` `"hmac-sha256-v1"`); every open task uses
plain streams. Owner amendment of hard invariant 2 (one sentence, O5): *for
hidden suite tasks a sample stream may take its entropy from HMAC-SHA-256 of
the seed and the stream key instead of the seed itself; the default path is
unchanged and world streams refuse a keyed seed.*

For a sample seed $s \in [0, 2^{128})$ and the spawn key $(k_0, k_1,
\dots, k_m)$ of a sample stream ($k_0 = 1$ = `Domain.SAMPLE`, $k_1$ =
`crc32(root)`, then `crc32` of each sub-name, §2):

$$
E(s, k) = u_{128}\big(\text{HMAC-SHA-256}(\text{key} = s \text{ as 16 bytes big-endian},\ \text{msg} = \texttt{b"insbench.keyed-stream.v1"} \,\|\, \operatorname{be32}(k_0) \,\|\, \dots \,\|\, \operatorname{be32}(k_m))\big),
$$

and the stream is `Generator(PCG64DXSM(SeedSequence(entropy=E(s, k),
spawn_key=k)))`. In `insbench/rng.py`:

```python
class KeyedSeed(int):
    """A sample seed whose streams take their entropy from HMAC-SHA-256 (D-160; internal)."""

    __slots__ = ()


KEYED_STREAM_LABEL: Final = b"insbench.keyed-stream.v1"


def keyed_entropy(seed: int, key: tuple[int, ...]) -> int:
    message = KEYED_STREAM_LABEL + b"".join(word.to_bytes(4, "big") for word in key)
    return int.from_bytes(hmac.digest(seed.to_bytes(16, "big"), message, "sha256")[:16], "big")
```

- `check_seed(value, name)`: validation and messages unchanged; it returns
  `value` itself when `type(value) is KeyedSeed`, otherwise `int(value)`
  as today.
- `sample_stream(seed, name, *path)`: `checked = check_seed(seed, "seed")`,
  then `key = spawn_key(Domain.SAMPLE, name, *path)` (the order of v0.4, so
  a call with a bad seed and a bad name raises what it raised in v0.4,
  D-198); the entropy is
  `keyed_entropy(checked, key)` if `type(checked) is KeyedSeed`, else
  `checked`; then `_generator(entropy, key)`.
- `world_stream(dgp_seed, ...)` raises `TypeError("dgp_seed must not be a
  KeyedSeed: world streams are never keyed")` for a `KeyedSeed`.
- Children made by `Generator.spawn` (the three children of every
  `corruption/errors/<column>` and of `corruption/exposure`, §13.2) descend
  from the keyed parent and need nothing.
- For a plain `int` the executed code is that of v0.4: every existing
  world, golden file and stream-spy test is unchanged; no new root, no new
  knob, no public signature changes. `KeyedSeed` is internal, used only by
  `insbench.suite._build`, which passes `seed=KeyedSeed(sample_seed(T))` to
  `make_task` for a hidden task.
- The type flows through every `seed: int` parameter to `sample_stream`
  (17, 17, 27, 29 and 47 sample streams at levels 0–4, every one keyed);
  the world of a keyed task equals the plain task's (`dgp_seed` is a plain
  `int`). `Task.seed` returns the `KeyedSeed`; pickling keeps the class.
- `Task.__repr__` of a task with a `KeyedSeed` is one line that ends in
  `dgp_seed=<hidden>, seed=<keyed>)`, without the lines on data, defects and
  amounts: the world seed gives the truth of the published test rows, and a
  total minus that of the published training part gives the total of the test
  part (D-213). `Card.__post_init__` raises `TypeError` unless `type(dgp_seed) is int
  and type(seed) is int` (D-178, package CARD5), so `Task.card()` of a
  hidden task raises; a hidden task's `task.json` is built from the knobs
  and the published frames (§14.6).
- `KeyedSeed(s) == s` and their hashes are equal, so no cache or mapping in
  insbench may be keyed by a seed (none is in v0.4; a test keeps it so).

Security argument: recovering the state of one sample stream gives
$E(s, k)$ of that stream only; obtaining $s$, or $E$ for another stream,
from it means inverting HMAC-SHA-256 with a 128-bit key. The secrecy of
the frailties, the counts, the amounts, the corruption draws and the split
then rests on HMAC-SHA-256 and on the fact that these streams publish no raw
output of single draws, not on PCG64DXSM.

#### 14.5.6 Test vectors

Practice key, computed with Python's `hmac` and `hashlib` and numpy 2.5.3
(a probe of the design; the same code reproduces the vectors of the
earlier draft of this design under its older descriptor). They are final for the
definition of `suite-practice` in §14.4 and are pinned in
`tests/suite/vectors.json` (SUITE-A) and `tests/golden/data/keyed_streams.json`
(KEYED).

| Quantity | Value |
| --- | --- |
| $K$ (practice, public) | `000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f` |
| `knobs_sha256`, level 2, the 29 names of §13.1, no override | `438f2dc2541d35dc055d812a2022f0061ee422d380c41abfcd699870fefc4eee` |
| $\operatorname{canon}$(descriptor), `suite-practice`, `L2-H01` | `{"build":1,"generator":"1.0.0","knobs_sha256":"438f2dc2541d35dc055d812a2022f0061ee422d380c41abfcd699870fefc4eee","level":2,"n_policies":200000,"sample_streams":"hmac-sha256-v1","split":{"kind":"random","test_size":"0.2"},"suite":"suite-practice","task":"L2-H01"}` |
| `descriptor_sha256` | `fccd038d3b9b805cd1f6597365d28b73a591b482f669bf66d500bbaf32d2b3a6` |
| $T$ | `f08f2df88bd2f21473fa9d48df613bf529f3e9d101df8f59513b7c1ca9d7b13a` |
| $\text{dgp\_seed}_0$, $\text{dgp\_seed}_1$ | 117662993960944967260454627359260494990, 298255241250367615877184368964315267369 |
| `seed` | 137036052288502636482370491255370861971 |
| `order_0` | `19411c8b9acf7108b0bc8248ac4daed0c5e430b3c707a3d8bc57ae25ab3c7466` |
| relabelling, $n$ = 8 | generator ids 1, …, 8 → published ids 2, 5, 7, 6, 3, 4, 8, 1 |
| `task_commitment` | `b15bc47d9cbd753b4de29423d2aded864cec1b7783c159a6f4c3d9e2ae26cb01` |
| `key_commitment`, `suite-practice` | `28edc3e966301270f64d663c6cb1890bbdf5977fc72462ee3725b5d90133e154` |
| `key_commitment`, `suite-tiny` | `655d74962af6584f160e87ea3ec08dcb1b685a2862253d94caa3bac3dda5c0ef` |
| $K_\text{mac}$, `suite-practice` | `5207dc5deb562cf00742fc71dc98c94b85b03de9dd6aaf2f3cbd8273631f48c7` |
| spawn keys | `features/density` (1, 3217087507, 3232262906); `frailty` (1, 4074482481) |
| message of $E$, `features/density` | `696e7362656e63682e6b657965642d73747265616d2e763100000001bfc0dc13c0a86afa` |
| $E(0, \texttt{features/density})$ | 18280096342012274463648316400985504994; first two raw outputs of the stream (`random_raw(2)`): 12636349799748961800, 5888097396091307723 |
| $E(\texttt{seed}, \texttt{features/density})$, `seed` of `L2-H01` above | 149046670116333885419823486456485798520; raw outputs 4120894166422074530, 7177199756356441878 |
| $E(\texttt{seed}, \texttt{frailty})$ | 202938701701895548091075359184316194754 |

#### 14.5.7 The key

- **Generation** (D-165). $K$ = `secrets.token_bytes(32)`, by
  `insbench suite keygen --out PATH --suite NAME` (§14.6), run by the owner
  in their own terminal, outside any agent session (runbook step 17). The
  file is created with `os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
  0o600)` and holds 64 lower-case hex characters without a newline; an
  existing file is refused. The command prints one line, `<suite> key
  commitment <64 hex>`, and nothing else.
- **Input.** Every command that needs a key takes exactly one of
  `--key-file PATH` and `--key-env NAME`, never the value. `parse_key`
  strips ASCII white space and accepts exactly 64 characters of
  `[0-9a-fA-F]`; anything else raises `ValueError("the key must be 64
  hexadecimal characters")`, a fixed text that never echoes the input. An
  unset variable raises `ValueError("environment variable NAME is not
  set")`. An argument that looks like a key (32 or more consecutive
  hexadecimal characters) or is not a valid variable name is never repeated:
  `ValueError("give the name of a variable or the path of a file, never the
  key itself")` (D-213).
- **Practice rules** (`check_key(key, definition)`, before any task is
  built; each failure is a `ValueError`, exit status 2):
  - practice suite, key ≠ `PRACTICE_KEY`: `"suite-tiny is a practice
    suite: only the public practice key is accepted"`;
  - non-practice suite, key = `PRACTICE_KEY`: `"the practice key is
    refused for suite-2027.1"`;
  - non-practice suite with `key_commitment` `null`: `"suite-2027.1 has no
    key commitment yet"`;
  - `key_commitment(key, suite)` ≠ the recorded one: `"the key does not
    match the key commitment of suite-2027.1"` (this also catches an empty
    or mistyped secret before a build starts).
- **Custody** (D-186, owner-approved: O4). The key of `suite-2027.1` is
  the secret `INSBENCH_SUITE_KEY` of the GitHub environments
  `suite-2027-1` (verification and scoring) and `suite-2027-1-build`
  (build, owner as required reviewer) of this repository, plus one offline
  copy held by the owner; scoring runs unattended in Actions (§14.9). No
  key exists until the owner creates one; the lead never creates, sees or
  stores a real key. The practice key `000102…1f` is public by design and is
  the only key in the repository (`leaderboard/practice.key`).
- **Import rule** (D-165; `tests/test_hygiene.py`): `secrets` and
  `os.urandom` only in `insbench/suite/_keys.py`; `hmac` only in
  `insbench/rng.py` and `insbench/suite/`; `hashlib` only there and in
  `insbench/_digest.py`.
- **Rotation.** A key belongs to one suite name for ever; keys are never
  derived from one another and never reused. A new key means a new suite
  name (for example `suite-2027.2`): a new definition with a new
  `key_commitment` and descriptors recomputed with the new name, hence
  unrelated hidden worlds; new environments; the open tasks keep their
  seeds.
- **Leak** of $K$ or of a task key (or a well-founded suspicion): the suite
  is retired with the date of the leak (no hidden result after it is
  accepted, §14.8); its table stays, marked retired; `suite-2027.2` is cut
  as under rotation, built once (about 25–30 min of runner time
  *(prov.)*), and the reference entries are rerun. A leak of the practice
  key is not an event.
- **Planned retirement.** `insbench suite reveal` writes the task keys $T$
  of the chosen hidden tasks (all 72, or one for an audit or a dispute),
  never $K$; the lead commits the manifest with status `retired` and
  `task_key` per revealed task (§14.6). Anyone checks
  `task_commitment(T)` against the manifest and rebuilds the task without
  $K$: `dgp_seed` = `world_seed(T, world_attempt)`, `seed` =
  `sample_seed(T)`, the relabelling from $T$. $K$ is never published,
  because it also keys the ledger MAC (D-169).

#### 14.5.8 What an attacker learns from the published files

Hidden task, keyed streams and relabelling in force (O5), attacker with the
source code, every published file of the suite, the manifest and unlimited
computation short of breaking HMAC-SHA-256.

| Published item | What it gives | Bound or reason |
| --- | --- | --- |
| features, recorded exposure, `start_date` of all $n$ policies (both parts) | their own values; about 52 raw bits per row of `features/density`, about 55 of each even `aux_*` (levels 2–4), 10.8 of `timeline/start` | inverting one stream needs PCG64DXSM state recovery from partial, unordered outputs, and yields $E$ of that stream only: values already published, except the residuals below |
| training `claim_count`, `claim_date`, `amount` | likelihood information about the world: the task itself | `dgp_seed` is 128 bits of PRF output; no world stream publishes a raw output |
| published `policy_id`, row order | nothing about the generator index | a permutation from HMAC under $T$ |
| `claim_id` (1…$m$ per file) | nothing about test claims | renumbered (§14.5, relabelling) |
| `world_attempt`, `n_copies`, row counts | that earlier world candidates raised; sizes known by design | — |
| `task.json` | knobs, feature DAG and observation model (functions of the knobs), statistics of the published training file | every number recomputable from the published files (§14.6) |
| manifest | digests of published files; `key_commitment`, `task_commitment` | HMAC outputs: nothing about $K$ or $T$ |
| **residual 1:** ties on the boundary start day of the out-of-time split (`L4T`) | among the $m$ policies of the boundary day, $k$ of them in the test part, the test-side ones have the smaller generator ids (`lexsort((policy_id, -start_day))`, §12.9): at most $\log_2\binom{m}{k}$ bits of generator order; $m \approx n/1826 \approx 110$ at 200 000 policies; 3.8 bits in a design probe ($n$ = 20 000, $m$ = 14, $k$ = 13) | the generator order serves only attacks on consecutive outputs, which keyed streams make useless |
| **residual 2:** exposure streams at level 4 | the recorded exposure equals the clean one for most rows, so `exposure/full` and `exposure/partial` publish raw output; inverted (PCG64DXSM recovery plus the order), they give the clean exposure, the scoring weight, of test rows whose artefact is not visible (37 of 4 000 test rows in a design probe: 45 differ, 8 exceed one year) | needs a break of PCG64DXSM and the order; accepted |
| **residual 3:** amount ratios at levels 0–3 | two claims of one policy are consecutive draws of `amounts` and $\mu_0$ cancels in their ratio, a function of two raw 52-bit keys; inverted, `amounts` gives the draws of test claims without their policies | no single draw is published raw; not exploitable as far as known |
| level-4 clean `density` of a test row with a defective published value | the clean value | needs a break of PCG64DXSM of `features/density` and the order |
| Scores | what the leaderboard returns | §14.8 (floor, whole cells, grid, quotas) |
| never derivable | $K$, $T$, `dgp_seed`, `seed`, test counts and claims, $\lambda$, $\mu$, `pp` of any policy, the frailties | — |

`docs/suite.md` (package DOCS) lists the three residuals in these words.

**Tests.** KEYED (`tests/test_rng.py`, `tests/suite/test_keyed.py`,
`tests/golden/data/keyed_streams.json`): the $E$ vectors above;
`check_seed` keeps the type; `sample_stream(KeyedSeed(s), ...)` equals the
direct construction; `world_stream` raises `TypeError`; a spy on
`_generator` shows that every sample stream of a keyed task at levels 0–4
(17, 17, 27, 29, 47) gets an entropy other than the seed and the same stream
names as the plain task, and that the world equals the plain task's; plain
seeds leave every golden file unchanged; a pickle round trip keeps the type
and the split. API (`tests/test_api.py`): `repr` of a keyed task shows
`seed=<keyed>` and no digit of the seed. CARD5 (`tests/test_card.py`): a
non-`int` seed type is refused. SUITE-A (`tests/suite/test_keys.py`,
`tests/suite/vectors.json`): every vector of the table; $F$ refuses an
empty field, 0x1F, a space and non-ASCII; changing any one descriptor field
changes $T$ and both seeds; a knob added at its default outside
`knob_names` changes no seed; a changed knob in `knob_names` raises
`SuiteMismatch("descriptor")`; `relabelling` is a permutation, maps back
exactly, and its order is uncorrelated with the generator index; claim ids
are $1, \dots, m$ in the sort order above; `KEY_PURPOSES` and
`TASK_KEY_PURPOSES` are exactly the lists above; the four practice rules;
`write_key` refuses an existing file and sets mode 0600 on POSIX; no output
of a practice build, and no written file after decompression, contains
$K$, a task key or a hidden seed in decimal or hex; an injected failure
with a seed in its message prints only the task label and the exception
class.

### 14.6 Published files, manifest and verification

Decisions: D-161 (files, manifest; owner: `start_date` in the test part,
O5), D-162 (truth custody and gate), D-163 (pinned environment), D-164
(build gating, release order), D-175 (provisional names), D-081 (CSV),
D-165. Three interfaces were fixed by the lead on 2026-12-17 before the
implementation and are given here verbatim: C1 (`load_part`), C2
(`TruthTable`) and C3 (`published_frames`).

#### 14.6.1 Files

Layout: `<root>/<task>/<file>` per task, suite-level files in `<root>/`.

| File | Open | Hidden | Rows | Columns, in this order |
| --- | --- | --- | --- | --- |
| `task.json` | yes | yes | — | the task file below |
| `train_policies.csv.gz` | yes | yes | one per training record: 160 000; at level 4 plus the copies | `policy_id`, the columns of `X` in `X` order, `exposure` (recorded), `claim_count`, `start_date` |
| `train_claims.csv.gz` | yes | yes | one per training claim | `policy_id`, `claim_id`, `amount`, `claim_date` |
| `test_policies.csv.gz` | yes | yes | 40 000 | `policy_id`, the columns of `X` in `X` order, `exposure` (recorded), `start_date`; never a claim field |
| `test_labels.csv.gz` | yes | never | 40 000 | `policy_id`, `claim_count` |
| `test_claims.csv.gz` | yes | never | one per test claim | as `train_claims` |
| `truth.csv.gz` | yes | never | $n$ = 200 000, ascending `policy_id` | `policy_id`, `part` (`"train"` or `"test"`), `exposure` (clean), `lambda_true`, `mu_true`, `pp_true`: from `task.clean_data(task.data)` and `task.truth(...)` of it |
| `clean_policies.csv.gz` | `L4`, `L4T` | never | $n$ | `task.clean_data(task.data).to_frame()`: the `policies_clean` table of §13.11 |
| `card.json` | yes | never | — | `task.card().to_json() + "\n"` |
| `<root>/manifest.json` | | | — | below |
| `<root>/postcodes-2000.csv.gz` | | | 2 000 | `postcode_table(2000)`: `postcode`, `region`, `x`, `y`, `col`, `row` (a function of the knob `n_postcodes` only; levels 3–4) |
| `<root>/README.txt` | | | — | below |

`test_policies` has the same columns in open and hidden tasks, so one
participant pipeline serves both; the test labels of an open task are a
separate file. `start_date` is published in every test part (D-161,
owner-approved: O5, "only the features, the exposure and the start date of
the test part are published").

| Column | dtype of the published frame | CSV text | Digest |
| --- | --- | --- | --- |
| `policy_id`, `claim_id`, `claim_count`, `driver_age`, `col`, `row` | int64 | decimal integer | exact |
| `licence_years`, `bonus_malus`, `vehicle_age`, `vehicle_power` | int64; float64 holding integers and NaN iff `missing_rate` > 0 (level 4, §13.6) | decimal integer; empty field = missing | exact; float when float64 |
| `vehicle_brand`, `fuel`, `region`, `area`, `vehicle_model`, `postcode` | `category`, the categories and order of `task.json` | label; empty field = missing | exact |
| `density`, `aux_01`–`aux_10`, `exposure`, `amount`, `lambda_true`, `mu_true`, `pp_true`, `x`, `y` | float64 | shortest repr; empty field = missing | float |
| `start_date`, `claim_date` | `datetime64[s]`, every value a midnight | `YYYY-MM-DD` | exact |
| `part` | str | `train` or `test` | exact |

**`published_frames`** (interface C3, bound verbatim; package SUITE-A):

```python
def published_frames(train: Dataset, test: Dataset,
                     published_id: NDArray[np.int64] | None, *, visibility: str
                     ) -> dict[str, pd.DataFrame]
```

- It receives the two split parts and the relabelling and nothing else: no
  `Task`, no world, no truth, no seed. `published_id[i]` is the
  published id of the policy with generator id `i + 1`; `None` means "keep
  the generator ids and the native order" (open tasks).
- Result: file stem -> exactly the frame that is written.
  `visibility="hidden"`: `train_policies`, `train_claims`, `test_policies`.
  `visibility="open"`: the same three plus `test_labels` (`policy_id`,
  `claim_count`) and `test_claims`.
- `test_policies` has `policy_id`, the feature columns in `X` order,
  `exposure` (the recorded one) and `start_date`, and never a claim field.
  With a relabelling, rows are in ascending published id, a copy record
  (level 4, training part only) keeps the offset rule on the published id
  (`COPY_ID_OFFSET + published id of its policy`) and follows its original,
  and claim ids are renumbered 1..n inside each claims file in (published
  policy id, claim date, original claim id) order.
- `truth.csv.gz`, `card.json` and `clean_policies.csv.gz` of open tasks,
  `task.json` and the scoring table are produced by other functions of
  `_build.py` that do receive the `Task`.

Further rules: without a relabelling the frames are `train.to_frame()`,
`train.claims`, `test.to_frame()` without `claim_count`,
`test.to_frame()[["policy_id", "claim_count"]]` and `test.claims`, each with
a fresh `RangeIndex`. `visibility` must be `"hidden"` with an array or
`"open"` with `None` (D-160: open tasks are never relabelled); any other
combination, or a `published_id` that is not a permutation of
$1, \dots, n$, raises `ValueError`. An AST test checks that
`published_frames` names none of `truth`, `clean_data`, `card`,
`lambda_true`, `Task`, and that `task_document` names none of `truth`,
`clean_data`, `card`, `evaluate`, `data`.

**CSV and gzip** (D-081, §13.11). A frame is written by
`frame.to_csv(buffer, index=False, lineterminator="\n", encoding="utf-8",
date_format="%Y-%m-%d")` after the float64 columns of
`insbench.missingness.INTEGER_COLUMNS` are converted to pandas' nullable
`Int64` (so integers are written without a decimal point and NaN as an
empty field, as `insbench generate` does). Floats are written as their
shortest repr, categoricals as labels, a missing value as an empty field.
The CSV bytes are compressed as one gzip member by
`gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9,
mtime=0)`: level 9, `mtime` 0, no file name. A rewrite on one machine gives
the same bytes; compressed bytes are not promised across zlib builds, so
equality across systems is defined by column digests and
the file `sha256` is checked for downloads and inside the pinned
environment only (D-161). The reader is `pandas.read_csv(...,
dtype=<from task.json>, keep_default_na=False, na_values=[""],
float_precision="round_trip")`, then categories and dates are restored
from `task.json`; it reads every float exactly. The pandas default parser
(before pandas 3.1) is off by up to about $10^{-12}$ relative, harmless for
modelling and stated in `README.txt`. Functions of `_files.py`:
`csv_gz_bytes(frame) -> bytes`, `read_csv_gz(source, columns,
categories) -> pd.DataFrame`.

#### 14.6.2 `task.json` (schema `insbench.suite.task/1`)

Written as `json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=True,
allow_nan=False) + "\n"` by `_build.task_document(spec, task, frames, *,
world_attempt)`, one of the functions of C3 that receive the `Task`: it
reads from `task` only `task.knobs`; every other value comes from `spec`,
the published frames (the names of the feature columns are those between
`policy_id` and `exposure` of `train_policies`) and the recorded attempt.
Same keys for open and hidden tasks:

| Key | Open task | Hidden task |
| --- | --- | --- |
| `schema` | `"insbench.suite.task/1"` | the same |
| `suite`, `task`, `cell`, `world`, `visibility` | from the definition | the same |
| `level`, `n_policies`, `split` (`{"kind", "test_size"}`), `targets` | from the definition | the same |
| `build`, `generator`, `knob_names` | from the definition | the same |
| `knobs` | `TaskSpec.knobs()` (resolved, restricted to `knob_names`) | the same |
| `knobs_sha256` | SHA-256 hex of $\operatorname{canon}$(`knobs`) | the same |
| `descriptor_sha256` | `null` | the recorded value |
| `sample_streams` | `"plain"` | `"hmac-sha256-v1"` |
| `ids` | `"generator"` | `"relabelled"` |
| `dgp_seed`, `seed` | decimal strings | `null` |
| `world_attempt` | `null` | int, as in the manifest |
| `feature_dag` | `insbench.portfolio.feature_dag(knobs)`, as in the card (a function of the knobs, D-020) | the same |
| `corruption` | `insbench.task._corruption_description(knobs, X columns)`, as `Card.corruption` (§13.11); `null` without defects | the same |
| `columns` | file stem → list of `[name, dtype]` pairs in column order, for every CSV file of the task; dtype one of `"int64"`, `"float64"`, `"category"`, `"datetime64[s]"`, `"str"` | the same |
| `categories` | column → `{"labels": [...], "ordered": bool}` for every `category` column of the task's files, labels in category order | the same |
| `train` | `n_records`, `n_policies`, `n_copies`, `n_claims`, `total_exposure`, `observed_frequency`, `total_amount` | the same |
| `test` | `n_policies`, `total_exposure` | the same |
| `insbench_version`, `numpy_version` | of the builder (provenance; left out of the digest) | the same |
| `data_license`, `disclaimer` | `card.DATA_LICENSE` (`"CC0-1.0"`), `card.DISCLAIMER` | the same |

Statistics, all from the published frames: `n_records` = rows of
`train_policies`; `n_policies` = its rows with `policy_id` <
`COPY_ID_OFFSET`; `n_copies` = `n_records − n_policies`; `n_claims` = rows
of `train_claims` (= the sum of `claim_count`); `total_exposure` =
`math.fsum` of its `exposure` (recorded, copies included);
`observed_frequency` = `n_claims / total_exposure`; `total_amount` =
`math.fsum` of `amount`; `test.n_policies` = rows of `test_policies`;
`test.total_exposure` = `math.fsum` of its `exposure`.

A hidden `task.json` never holds: a seed, $K$, $T$, an order key, the
`world` block or the `calibration` and `by_start_year` blocks of a card, a
statistic that involves a test count, a test claim, a truth value or a clean
value (the clean exposure included). An open task's full card is
`card.json`.

#### 14.6.3 Column digest (D-161; `insbench/_digest.py`, package OPEN)

One definition for the frozen manifest (D-177) and the suite manifests.

- **Exact column** (integer, boolean, categorical or string labels,
  `datetime64`): `exact_digest(values)` = `{"kind": "exact", "n": n,
  "sha256": SHA-256 hex of canonical_bytes(values)}`. `canonical_bytes` is
  dtype-independent: labels become `b"str:"` and their compact ASCII JSON
  list (missing = `null`), so category codes and category order do not
  count; booleans count as 0 and 1; integers become `b"i64:"` and
  little-endian int64 (or `b"u64:"` and uint64 above the int64 range);
  `datetime64` values become `b"M8ns:"` and little-endian int64
  nanoseconds since 1970-01-01, whatever their unit (NaT as the smallest
  int64).
- **Float column**: `float_digest(values)` = `{"kind": "float", "n": n,
  "nan_sha256", "abssum", "sum", "sumsq", "min", "max", "wsum"}`:
  `nan_sha256` is the SHA-256 hex of the NaN mask as `uint8` bytes; the other
  fields are over the non-NaN values $v_i$, $i$ the 0-based row index:
  $\sum |v_i|$, $\sum v_i$, $\sum v_i^2$, min, max and $\sum_i v_i \vartheta_i$
  with $\vartheta_i = ((i \cdot 2654435761) \bmod 2^{32})/2^{32}$ (a permutation of the
  rows changes it); sums by `math.fsum`; `min` and `max` are `null` when
  every value is NaN.
- **Equality** (`compare_column_digest`): equal kinds and `n`; exact:
  equal `sha256`; float: equal `nan_sha256`, $|a - b| \le 10^{-10}
  \max(|a|, |b|)$ for `min`, `max` and `sumsq`, and $|a - b| \le 10^{-10}
  \max(\texttt{abssum}_a, \texttt{abssum}_b)$ for `sum` and `wsum`
  (`RTOL` = 1e-10, the float tolerance of invariant 1).
- **JSON document** (a card, `task.json`): `json_digest(document)` =
  `{"skeleton_sha256": SHA-256 hex of the canonical JSON (sorted keys,
  compact separators, ensure_ascii) with every float replaced by the string
  "<float>", "floats": float_digest of its floats in the order of that
  canonical JSON}`; `compare_json_digest` compares both parts.
- `column_digest(values)` chooses by dtype: float dtypes get the float
  digest, everything else the exact one. The kind of a column is therefore
  the one of the table above (the four integer features are float columns
  at level 4).

#### 14.6.4 `manifest.json` (schema `insbench.suite.manifest/1`)

One per suite. Written as `json.dumps(doc, indent=1, sort_keys=True,
ensure_ascii=True, allow_nan=False) + "\n"`. Nothing in it is computed from
unpublished data, so it is public. Example (one task, one file, one column
of each kind):

```json
{
 "archives": [{"bytes": 0, "cell": "L2", "name": "suite-2027.1-L2-hidden.zip",
               "sha256": "<64 hex>", "tasks": ["L2-H01", "..."], "visibility": "hidden"}],
 "base_url": "https://github.com/OWNER/REPO/releases/download/suite-2027.1/",
 "generator": {"commit": "<40 hex>", "insbench_version": "1.0.0", "lock_sha256": "<64 hex>",
               "numpy_version": "2.5.3", "platform": "Linux-x86_64", "python": "3.12.8"},
 "key_commitment": "<64 hex>",
 "retired": null,
 "schema": "insbench.suite.manifest/1",
 "shared": [{"bytes": 0, "columns": ["..."], "path": "postcodes-2000.csv.gz", "rows": 2000, "sha256": "<64 hex>"},
            {"bytes": 0, "path": "README.txt", "rows": null, "sha256": "<64 hex>"}],
 "status": "complete",
 "suite": "suite-2027.1",
 "tasks": [
  {"cell": "L2", "task": "L2-H01", "task_commitment": "<64 hex>", "task_key": null,
   "visibility": "hidden", "world_attempt": 0,
   "files": [
    {"bytes": 0, "json": {"floats": {"kind": "float", "...": "..."}, "skeleton_sha256": "<64 hex>"},
     "path": "L2-H01/task.json", "rows": null, "sha256": "<64 hex>"},
    {"bytes": 0, "path": "L2-H01/train_policies.csv.gz", "rows": 160000, "sha256": "<64 hex>",
     "columns": [
      {"digest": {"kind": "exact", "n": 160000, "sha256": "<64 hex>"}, "name": "policy_id"},
      {"digest": {"abssum": 0.0, "kind": "float", "max": 0.0, "min": 0.0, "n": 160000,
                  "nan_sha256": "<64 hex>", "sum": 0.0, "sumsq": 0.0, "wsum": 0.0}, "name": "density"}]}]}]
}
```

| Field | Content |
| --- | --- |
| `schema` | `"insbench.suite.manifest/1"` |
| `suite` | the suite name |
| `status` | `"open-only"`, `"complete"` or `"retired"` (below) |
| `key_commitment` | the definition's value (`null` while the definition has none) |
| `generator` | the build that wrote the files: `insbench_version` (`insbench.__version__`), `commit` (`--commit`, default the environment variable `GITHUB_SHA`, else `null`), `numpy_version` (`numpy.__version__`), `python` (`platform.python_version()`), `platform` (`f"{platform.system()}-{platform.machine()}"`), `lock_sha256` (SHA-256 hex of the file given by `--lock`, the lock file of D-163, else `null`); `null` for a manifest written by `build --manifest-only` |
| `base_url` | the download location of the release assets (`--base-url` of `build`), or `null` |
| `archives` | one entry per archive written: `name`, `cell`, `visibility`, `bytes`, `sha256`, `tasks` (labels in definition order) |
| `shared` | the suite-level files: `path`, `bytes`, `sha256`, `rows` and `columns` for the postcode table; `rows` `null` and no `columns` for `README.txt` |
| `tasks` | one entry per task in definition order: `task`, `cell`, `visibility`, `world_attempt` (hidden: int in 0–15; open: `null`), `task_commitment` (hidden: 64 hex; open: `null`), `task_key` (`null`, or the revealed $T$ in hex in a retired manifest), `files` |
| `files` | per file of the task, in the order of the file table: `path` (`<task>/<file>`), `bytes`, `sha256` (of the file as written, compressed for `.gz`), `rows` (CSV: data rows; JSON: `null`); a CSV file has `columns`, the list of `{"name", "digest"}` in column order; a JSON file has `json`, the `json_digest` of the document after `strip_versions` |
| `retired` | `null`, or `{"date": "YYYY-MM-DD", "reason": R}` with R `"planned"` or `"leak"` |

`strip_versions(document)` (`_manifest.py`) removes the keys of
`VERSION_FIELDS = ("insbench_version", "numpy_version", "python",
"platform")` at every depth of a JSON document (D-161); `generator`,
`build` and every other key stay.

Statuses:

- **`open-only`**: `tasks` holds exactly the open tasks. Written by `build
  --open`, or by `build --open --manifest-only` at any version, in which
  case every `bytes` and `sha256` is `null`, `generator` is `null` and
  `archives` is empty. Its `key_commitment` is not compared with the
  definition's, because it is written before the key exists. The committed manifest of `suite-2027.1` is of this
  kind from the package DATA until the hidden build (D-164, step 7a).
- **`complete`**: every task of the definition; every `bytes`, `sha256`
  and `generator` filled; hidden entries carry `world_attempt` and
  `task_commitment`; `key_commitment` equals the definition's. Written only
  by `build --all`. For `suite-2027.1` it is written by the hidden build at
  the release commit X on the runner (open and hidden halves in one run) and
  committed unchanged in the pull request "suite-2027.1 manifest" (commit
  X+1, D-164); its open entries must carry the same column and JSON digests
  as the open-only manifest they replace (`tests/suite/test_suite_2027_1.py`).
- **`retired`**: as `complete`, plus `retired` and `task_key` for every
  revealed hidden task (§14.5); committed by the lead.

**Where readers look** (D-161).
`read_manifest(suite, *, root=None, path=None) -> Manifest` reads `path` if
it is given and raises `ValueError("manifest <path> does not exist")` if
there is no such file: a mistyped path never falls back to the manifest of
the directory that is being checked (D-213). Otherwise it uses the first that
exists of: `<root>/manifest.json` (for a `.zip` root, the `manifest.json` in
the archive's directory); the package data
`insbench/suite/data/<suite>/manifest.json`. A later suite therefore needs
no package release, and a participant's fetched directory wins over an older
installed wheel. The scoring job passes `path` = the manifest on `main`
(§14.9). `read_manifest` refuses another schema or suite name and a
document that breaks the status rules, with `ValueError`. Names that become
paths are restricted for every suite: labels match `<cell>-O01` or
`<cell>-H01`, `shared` holds only `postcodes-2000.csv.gz` and `README.txt`, an
archive is named `<suite>-<cell>-<visibility>.zip` and lists the tasks of that
group. With a packaged definition of the suite the task list, the cells and
visibilities, the files of the file table and the six keys of `generator` are
checked too; a hidden task lists exactly `task.json`, `train_policies`,
`train_claims` and `test_policies` (D-213).

```python
@dataclass(frozen=True)
class Manifest:
    suite: str
    status: str
    key_commitment: str | None
    document: Mapping[str, Any]                         # the parsed file, read-only
    def task(self, label: str) -> Mapping[str, Any]     # ValueError for a task not in the manifest
    def file(self, path: str) -> Mapping[str, Any]      # path "<task>/<file>" or a shared file
    def n_test(self, label: str) -> int                 # rows of <label>/test_policies.csv.gz
    def column(self, path: str, name: str) -> Mapping[str, Any]     # the digest of one column
```

#### 14.6.5 Archives, release and sizes

- One stored ZIP per cell and visibility, `<suite>-<cell>-<visibility>.zip`
  (for example `suite-2027.1-L4T-hidden.zip`), holding the files of its
  tasks as members `<task>/<file>`, sorted by name, written by
  `_files.write_archive(path, members)`: `zipfile.ZipFile(path, "w",
  allowZip64=True)`, each member a `ZipInfo(name, date_time=(1980, 1, 1, 0,
  0, 0))` with `compress_type = ZIP_STORED`, `create_system = 3`,
  `external_attr = 0o100644 << 16`; no directory entries, no comment. The
  archive bytes are then a function of the member bytes.
- The GitHub release `suite-2027.1` (tag `suite-2027.1` at the builder
  commit X, D-164) holds the 12 archives as assets, plus `manifest.json`,
  `postcodes-2000.csv.gz` and `README.txt`: 15 assets, every one below the
  2 GiB limit of an asset. The build workflow creates it as a draft;
  publishing it is the owner's action (D-164, runbook step 22). Hidden
  archives must be hosted (nobody else can build them); open archives are
  hosted as the normative bytes of the open half and can also be built
  locally.
- Sizes at 200 000 policies, all *(prov.)* until `suite-2027.1` is built (12
  or 8 times the archives of one task, measured on `suite-practice`):

| Cell | Hidden archive | Open archive |
| --- | --- | --- |
| `L0` | 66 MB | 100 MB |
| `L1` | 66 MB | 100 MB |
| `L2` | 297 MB | 254 MB |
| `L3` | 310 MB | 265 MB |
| `L4` | 286 MB | 453 MB |
| `L4T` | 285 MB | 453 MB |
| total | 1.31 GB | 1.62 GB |

- `README.txt` (`_files.README_TEXT`, with the suite name filled in), UTF-8,
  LF: the suite name; `card.DISCLAIMER`; the data licence `CC0-1.0`; the
  layout of this section; the reading rules (gzip CSV, an empty field is a
  missing value, read floats with a correctly rounding parser such as
  `pandas.read_csv(..., float_precision="round_trip")`, dtypes and
  categories in `task.json`); that hidden test parts have no labels; the
  command `insbench suite verify DIR --suite <suite>`, which uses
  `DIR/manifest.json` if it is present, and `--manifest PATH` to compare with
  a trusted copy.
- Suite files are never committed to git (a test asserts that no
  `*.csv.gz` or `*.zip` under a suite directory is tracked); package data
  holds only `definition.json` and `manifest.json` per suite.

#### 14.6.6 Reading a part: `load_part` (interface C1, bound verbatim)

`load_part` (`insbench/suite/_files.py`, re-exported from `insbench.suite`,
provisional):

```python
def load_part(root: str | os.PathLike[str], task: str, part: str) -> Dataset
```

- `root`: a directory that contains one folder per task
  (`<root>/<task>/task.json`, ...) or one suite archive (`.zip`) with the
  same layout. `task`: a task label such as `"L2-O03"`. `part`: `"train"`
  or `"test"`; anything else raises `ValueError`.
- Reads `task.json` and the gzip CSV files with
  `float_precision="round_trip"`, rebuilds the dtypes and the categoricals
  (categories and their order from `task.json`), and returns a `Dataset`
  whose rows are in file order and whose `policy_id` are the published ids.
- `"train"`: `claim_count` from `train_policies`, `claims` from
  `train_claims` (`policy_id`, `claim_id`, `amount`, `claim_date`),
  `start_date` from the column `start_date`.
- `"test"` of an open task: `claim_count` from `test_labels`, `claims`
  from `test_claims`.
- `"test"` of a hidden task: `claim_count is None`, `claims is None` (§14.10.2).
- For an open task, `load_part(root, t, p)` equals the corresponding part
  of `open_task(t).split(kind, test_size)` under `Dataset.__eq__` (a fast
  test on `suite-tiny`).

Further rules: `X` is every column between `policy_id` and `exposure`; a
missing `task.json`, an unknown schema or a task folder whose `task.json`
names another task raises `ValueError`; for an open test part the
`policy_id` of `test_labels` must equal that of `test_policies` row by row,
else `ValueError("test_labels and test_policies of L2-O03 disagree")`. A
hidden test part relies on `Dataset` accepting `claim_count=None` (§14.10.2,
package API).

#### 14.6.7 Truth tables and the truth gate

**`TruthTable`** (interface C2, bound verbatim; `insbench/suite/_truth.py`,
package SUITE-A, written first in that package):

```python
class TruthTable(NamedTuple):            # the test part of one task, rows in the published test order
    policy_id: NDArray[np.int64]         # published ids, equal to test_policies.policy_id
    exposure: NDArray[np.float64]        # CLEAN exposure (level 4: not the recorded one)
    lambda_true: NDArray[np.float64]
    mu_true: NDArray[np.float64]
    pp_true: NDArray[np.float64]

TruthSource = Callable[[str], TruthTable]          # task label -> truth table

def write_truth(path: str | os.PathLike[str], table: TruthTable) -> None    # <task>.truth.npz, mode 0600
def read_truth(path: str | os.PathLike[str]) -> TruthTable                  # np.load(allow_pickle=False)
```

The `.npz` holds exactly the five arrays under these names, uncompressed.
`read_truth` checks names, dtypes, equal lengths, finiteness and positivity
(`exposure`, `lambda_true`, `mu_true`, `pp_true` > 0) and raises
`ValueError` with a message that contains no value. SUITE-A provides
`scoring_table(task: Task, test: Dataset, published_id: NDArray[np.int64] |
None) -> TruthTable`; SUBMIT provides `task_score(prediction, truth:
TruthTable, target: str, *, power: float = 1.5) -> float` and
`score_submission(submission, manifest, truth: TruthSource, *, part,
rules=Rules())`, whose result is keyed `target -> cell label (str) ->
CellScore` (§14.8.2).

`write_truth` writes a new temporary file in the same directory (`O_CREAT |
O_EXCL`, mode 0600, `numpy.savez`, not `savez_compressed`) and renames it onto
`path`, so an existing file or link is replaced and never written through
(D-213). `repr(TruthTable)` is `TruthTable(<n> rows)`. `scoring_table` (`_build.py`): `truth = task.truth(test)`,
`exposure = task.clean_data(test).exposure`; `policy_id` = `test.policy_id`
without a relabelling, else `published_id[test.policy_id - 1]`; the rows are
then sorted by `policy_id` ascending, so they are those of `test_policies`.
Scoring from the table with the helpers of `insbench.metrics` equals
`Task.evaluate*` to $10^{-12}$ (test of SUBMIT; a design probe measured at most
$1.1 \times 10^{-16}$). No test claim is in the table.

**Truth gate** (D-162). No truth file of a hidden task is stored anywhere.
`_build.truth_table(spec, manifest, *, key=None, task_key=None) ->
TruthTable` regenerates the task with the recorded `world_attempt`, runs
the descriptor check (§14.5), computes `published_frames`, and requires
equality with the manifest entry, in this order, of:

1. every column digest of `test_policies` (and its rows and column names);
2. the exact digest of `train_policies.claim_count`;
3. the exact digests of `train_claims.policy_id` and
   `train_claims.claim_date`;
4. the row count of `train_claims`;
5. the float digest of `train_claims.amount`.

The test file is the same in every world of a cell for one sample seed
(D-162: measured at levels 2 and 4), so items 2–5 are what detect a wrong
world, a wrong key, a changed preset, a changed insbench or a numpy change
of a world-side distribution. The first difference raises
`SuiteMismatch` (kinds `rows`, `exact`, `float`, or `descriptor` from the
check); the gate fails closed: no table is returned, the command `truth`
writes nothing for that task, and in the scoring job every queue entry that
needs the task gets the non-counting event E900 (§14.9). Only then is
`scoring_table` computed. A test: a task regenerated with another `dgp_seed`
raises `SuiteMismatch` of kind `"exact"` (X4 of §14.14). In the scoring job
the tables exist as `<task>.truth.npz` in `$RUNNER_TEMP`, mode 0600,
deleted under `always()`, never uploaded (D-162, §14.9).

#### 14.6.8 Verification and `SuiteMismatch`

Three modes, the same in `verify` (Python) and `insbench suite verify`:

| Mode | Needs | Compares |
| --- | --- | --- |
| `files` | a directory (task folders or archives) or one archive with its manifest beside it, a manifest with `bytes` | every file of every selected task, every shared file and every archive present: exists, `bytes` and `sha256` equal; a file missing or not in the manifest (at the top level: a `.zip` or `.npz` file or a folder with a `task.json`; other entries are the user's own) |
| `regenerate` | the definition, a manifest with digests; for a hidden task a key or a revealed `task_key` | rebuilds each selected task in memory (recorded seeds or `world_attempt`), runs the descriptor check and the task commitment check (hidden), and compares every produced file with the manifest: rows and column names, every column digest, the `json_digest` of `task.json` and `card.json` after `strip_versions`; never bytes |
| `full` | both | `files`, `regenerate`, and every regenerated column against the same column read from the file by the loader: exact columns value by value; float columns with identical NaN positions and `numpy.isclose(read, regenerated, rtol=1e-10, atol=0)`; JSON files equal after `strip_versions` with floats at the same tolerance (`exact skeleton` or `float floats` otherwise). A hidden task that cannot be rebuilt (no key) gets the check of `files` only |

`regenerate` is the cross-platform check of the open half ("Suite (open)",
gate G5) and runs at any version; with a key it is also the check of the
hidden half in the pinned environment (D-163; mode `verify` of
`suite-hidden.yml`, §14.9.10); `files` checks a download; `full` checks a
downloaded directory against both. `regenerate` and `full` also rebuild the
postcode table. An empty result says that the files belong to the manifest
that was used, not that this manifest is the published one.

**Agreement check** (D-213, D-218), in all three modes: a manifest found
beside the files, with no explicit `manifest`, is compared with the packaged
one if that is `complete` or `retired`. An explicit manifest is the caller's
own choice of trust and is taken as it is.

- For each selected task a difference of `world_attempt`, of `task_commitment`
  or of the commitment of a revealed `task_key` is one `descriptor` line. Then
  every differing row count, column digest and JSON digest is a line of its
  own kind; other column names end the comparison of a table. The shared
  postcode table is compared in the same way.
- `bytes` and `sha256` are not compared, because compressed bytes depend on
  the platform. Instead, in the modes `files` and `full`, a file that agrees
  with the manifest beside it, but whose SHA-256 is not the packaged one, is
  read and its content compared with the packaged digests. An archive with
  another SHA-256 must hold exactly the files of its tasks (`rows`), each with
  the SHA-256 that the manifest beside it records (`bytes`). Without this step
  a manifest with true digests and the SHA-256 of another file would pass.
- `README.txt` holds no data and is not compared with the packaged manifest.
- Equal lines are printed once. The lines of the suite level (shared files,
  archives) come first in the result.

```python
class SuiteMismatch(Exception):                    # insbench/suite/_manifest.py
    KINDS: ClassVar[tuple[str, ...]] = ("descriptor", "exact", "float", "rows", "bytes")
    def __init__(self, task: str, kind: str, file: str | None = None,
                 column: str | None = None) -> None
    task: str             # task label, or the suite name for an archive or a shared file
    kind: str
    file: str | None      # file name inside the task folder, or the archive or shared file
    column: str | None    # column name; "skeleton" or "floats" for a JSON file
```

| Kind | Raised when |
| --- | --- |
| `descriptor` | the descriptor check fails (§14.5); the recorded `world_attempt`, or the recorded seeds of an open task, raise `WorldError`; the task commitment of the derived $T$ differs from the manifest |
| `exact` | an exact digest differs (`sha256` or `n`); a JSON skeleton differs; an exact value differs in `full` mode |
| `float` | a float digest differs; the floats of a JSON document differ; a float value or NaN position differs in `full` mode |
| `rows` | a file is missing or not in the manifest; a row count differs; the column names or their order differ |
| `bytes` | `bytes` or `sha256` of a file or an archive differs |

`str(SuiteMismatch)` is `"<task>: <kind>"`, `"<task>/<file>: <kind>"` or
`"<task>/<file>: <kind> <column>"`, for example `"L2-H01/train_policies.csv.gz:
exact claim_count"`. The text holds labels, file and column names and the
kind only: never a data value, a digest, a seed or a key.
`check_against_manifest(built, manifest)` raises the first mismatch of a
task; `compare_task(task, expected, actual, *, every=False)` returns, per
file, the first mismatch of that file, or with `every=True` (the agreement
check) all of them; files are compared in the order of the file table,
columns in column order.

#### 14.6.9 Module layout and names

| Module | Package | Content |
| --- | --- | --- |
| `insbench/suite/__init__.py` | SUITE-A; final exports by CLI | the provisional names below, docstring "Provisional (spec §14)" |
| `insbench/suite/_definition.py` | SUITE-A | `TaskSpec`, `SuiteDefinition`, `load_definition(path)`, `list_suites`, `get_suite`, `OPEN_SEED_BLOCKS`, validation (§14.4) |
| `insbench/suite/_keys.py` | SUITE-A | §14.5 |
| `insbench/suite/_build.py` | SUITE-A | `BuiltTask`, `build_task`, `published_frames`, `open_frames`, `task_document`, `scoring_table`, `truth_table`, `open_task`, `write_task`, `build_suite` |
| `insbench/suite/_files.py` | SUITE-A | `csv_gz_bytes`, `read_csv_gz`, `write_archive`, `README_TEXT`, `load_part`, `download` |
| `insbench/suite/_manifest.py` | SUITE-A | `SuiteMismatch`, `Manifest`, `read_manifest`, `write_manifest`, `manifest_file`, `packaged_manifest`, `strip_versions`, `VERSION_FIELDS`, `compare_task`, `disagreements`, `check_against_manifest`, `check_truth_gate`, `verify`, `run_verification` (`verify` with a key and a report per task, for the command) |
| `insbench/suite/_truth.py` | SUITE-A | `TruthTable`, `TruthSource`, `write_truth`, `read_truth` (C2) |
| `insbench/suite/_submission.py`, `_scoring.py` | SUBMIT | §14.7, §14.8 |
| `insbench/suite/_cli.py` | CLI | the commands below, registered by `insbench/cli.py` with `register`; `key_refusal` (an argument that looks like a key), `COMMANDS`, `REVEAL_SCHEMA`, `E900` |
| `insbench/suite/data/<suite>/definition.json`, `manifest.json` | SUITE-A (practice suites), DATA (`suite-2027.1`) | package data (`pyproject.toml`: `insbench/suite/data/**`) |

```python
@dataclass(frozen=True)
class BuiltTask:
    spec: TaskSpec
    task: Task
    train: Dataset
    test: Dataset
    published_id: NDArray[np.int64] | None     # None for an open task
    world_attempt: int | None                  # None for an open task
    task_commitment: str | None                # None for an open task

def build_task(spec: TaskSpec, *, key: bytes | None = None, task_key: bytes | None = None,
               world_attempt: int | None = None, commitment: str | None = None,
               definition: SuiteDefinition | None = None) -> BuiltTask
    # commitment: the recorded task commitment, compared before a world is generated;
    # definition: get_suite(spec.suite) by default; used by the key check
    # open task: no key; hidden task: exactly one of key (check_key, then T) and task_key (retired);
    # world_attempt None searches (build only), an int is the recorded value
def open_frames(task: Task, train: Dataset, test: Dataset) -> dict[str, pd.DataFrame]
    # "truth", and "clean_policies" in cells L4, L4T
def task_document(spec: TaskSpec, task: Task, frames: Mapping[str, pd.DataFrame], *,
                  world_attempt: int | None) -> dict[str, Any]
def truth_table(spec: TaskSpec, manifest: Manifest, *, key: bytes | None = None,
                task_key: bytes | None = None,
                definition: SuiteDefinition | None = None) -> TruthTable   # the gate, then scoring_table
def verify(root: str | os.PathLike[str] | None = None, *, suite: str = "suite-2027.1",
           tasks: Iterable[str] | None = None, mode: str = "files",
           manifest: str | os.PathLike[str] | None = None) -> list[str]
```

`verify` (public) returns one line per mismatch, `str(SuiteMismatch)`; an
empty list means equal. `mode` is `"files"` (needs `root`), `"regenerate"`
or `"full"` (needs `root`); it takes no key: in the last two modes a hidden
task that `tasks` names and that has no revealed `task_key` raises
`ValueError("task L2-H01 is hidden: regenerating it needs the key")`;
`tasks=None` selects every task of the manifest in the modes `"files"` and
`"full"` and every open or revealed task in mode `"regenerate"`. Everything
that can be refused is refused before the first task.
The key path is the command's.

**Provisional public names of `insbench.suite`** (D-175, owner-approved
bundle O2; no `UnlabeledPart`): `list_suites`, `get_suite`, `TaskSpec`,
`SuiteDefinition`, `open_task`, `load_part`, `verify`, `write_predictions`,
`finalize_submission`, `read_submission`, `score_submission`; `__all__` in
this order. The last four are specified in §14.7 and §14.8. Everything else
of `insbench.suite` is internal (underscore modules), including everything
that touches a key; `KeyedSeed` is internal to `insbench.rng`.

#### 14.6.10 Commands (`insbench suite …`, also `python -m insbench suite …`)

Provisional with the namespace (D-175): the help text of `insbench suite` and
of every sub-command starts with "Provisional (spec §14):". The parser,
error lines and exit statuses follow D-081: `insbench suite <command>:
error: <message> (see insbench suite <command> --help)`; status 0 success,
1 a mismatch, a failed task, a download or output problem (existing files
without `--overwrite`, write errors), 2 invalid arguments, an unknown suite,
task or cell, a missing, unreadable or refused key, a refusal of D-164, 3 for
`score` only (§14.7.6), 130 Ctrl-C. The commands `pack`, `finalize`,
`check-submission` and `score` are in §14.7.

```text
insbench suite list    [--suite NAME] [--json]
insbench suite build   --out DIR [--suite NAME] [--tasks LABEL ...] [--open | --hidden | --all]
                       [--key-file PATH | --key-env NAME] [--archives] [--manifest-only]
                       [--base-url URL] [--commit SHA] [--lock PATH] [--overwrite] [--quiet]
insbench suite verify  [DIR] [--suite NAME] [--tasks LABEL ...] [--open | --hidden | --all]
                       [--files | --regenerate | --full] [--manifest PATH]
                       [--key-file PATH | --key-env NAME] [--quiet]
insbench suite fetch   --out DIR [--suite NAME] [--cells CELL ...] [--open | --hidden | --all]
                       [--base-url URL] [--manifest PATH] [--overwrite]
insbench suite keygen  --out PATH --suite NAME
insbench suite truth   --out DIR [--suite NAME] [--tasks LABEL ...] [--manifest PATH]
                       [--key-file PATH | --key-env NAME] [--overwrite] [--quiet]
insbench suite reveal  --out PATH --suite NAME --confirm NAME (--tasks LABEL ... | --all-hidden)
                       (--key-file PATH | --key-env NAME) [--manifest PATH]
```

`--suite` defaults to `suite-2027.1` where it is optional. A key option
takes a path or a variable name, never the key.

- **`list`.** Without `--suite`: one line per suite of `list_suites()`:
  name, cells, open and hidden task counts, `practice` if so, the status of
  its packaged manifest. With `--suite`: one line per task: label, cell,
  level, split kind and test size, visibility, overrides. `--json`: the
  same rows as a JSON list on stdout. Never a seed.
- **`build`.** Selection `--open` (default), `--hidden` or `--all`,
  narrowed by `--tasks`. Checks, in order: arguments (`--manifest-only`
  only with `--open` and without `--tasks` and `--archives`; `--archives`
  not with `--tasks`); suite and labels; key options (`--hidden` and
  `--all` need exactly one, `--open` refuses one); `check_key` (§14.5); for
  a non-practice suite the refusals of D-164: `--hidden` or `--all` while
  the packaged manifest is `complete` or `retired` (`"suite-2027.1 is
  complete: a hidden build is refused"`), and any build that writes files
  while `insbench.__version__` differs from the definition's `generator`
  (`"suite-2027.1 is built by insbench 1.0.0 only, running
  1.0.0.dev0"`); then the output targets; then generation. It writes
  `DIR/<task>/<file>` for every selected task, the suite-level files, with
  `--archives` the ZIP of every (cell, visibility) group, and
  `DIR/manifest.json` when the selection is every open task (`--open`,
  status `open-only`) or every task (`--all`, status `complete`), never
  with `--tasks` or for `--hidden` alone. `--manifest-only` builds every
  open task in memory and writes only `DIR/manifest.json` (status
  `open-only`, no `bytes`, `sha256`, `generator`). `--base-url`,
  `--commit`, `--lock` are recorded in the manifest. Writes are
  all-or-nothing as in `generate` (D-081): hidden temporaries in DIR,
  renamed when every target is complete, removed on any failure or Ctrl-C.
  One line `<label> ok` per task unless `--quiet`, then `built N tasks (O
  open, H hidden) in DIR`.
- **`verify`.** Mode `--files` (default when DIR is given), `--regenerate`
  (default otherwise) or `--full`; `--files` and `--full` need DIR and a
  manifest whose `bytes` are filled (exit 2 otherwise: `"the manifest of
  suite-2027.1 records no file bytes; use --regenerate"`).
  Selection: `--all` (default), `--open` or `--hidden`, narrowed by
  `--tasks`, within the tasks of the manifest; regenerating a hidden task
  needs a key option or a revealed `task_key` (exit 2 otherwise:
  `"regenerating hidden tasks needs --key-file or --key-env; use --open"`).
  Exception: `--full` without a key checks the hidden tasks by their files
  only, unless `--hidden` is given or `--tasks` names one. If DIR is one
  archive, the selection is made among its own tasks.
  The manifest comes from `read_manifest(suite, root=DIR, path=--manifest)`;
  one found in DIR passes the agreement check of §14.6.8.
  Output: first `manifest: packaged (<status>)` or `manifest: <path>
  (<status>)`, also with `--quiet`; then, unless `--quiet`, `N hidden tasks
  are checked by their files only: no key` where that holds; one line per
  mismatch (`str(SuiteMismatch)`), `<label> ok` per equal task unless
  `--quiet`, then `verified N tasks: M mismatches`. Exit 0 iff no mismatch.
- **`fetch`.** Needs a manifest of status `complete` or `retired` (from
  `--manifest` or the package data; otherwise exit 2: `"suite-2027.1 has no
  published files yet (status open-only)"`) and a base URL (`--base-url`, or
  the manifest's `base_url`; `https` with a host, or `file`, without a query;
  exit 2 otherwise). Existing entries of DIR need `--overwrite` (exit 1
  otherwise). Downloads with `urllib.request` the archives of the selected
  cells (default all) and visibilities (default `--all`) and the two shared
  files (postcode table, `README.txt`); the `bytes` and `sha256` of each must
  equal the manifest's (otherwise exit 1 with `"<asset>: bytes"`). Extracts
  the archives: every member must be a `<task>/<file>` of the manifest
  (otherwise exit 1, `"unexpected member in <archive>"`), and none of its
  files may be missing (exit 1). Keeps the archives. `DIR/manifest.json` is
  written from the manifest in use, not downloaded: a manifest does not record
  itself. All or nothing: the command works in a new directory inside DIR and
  moves the entries into place at the end; a failed run leaves DIR as it was,
  and a link in DIR is replaced, never followed. Prints `<archive> ok` per
  archive, then `fetched K archives (N tasks) to DIR`. No new dependency.
- **`keygen`** (§14.5). Refuses a practice suite (exit 2, `"practice
  suites use the public practice key"`) and an existing file (exit 1).
  Prints only `<suite> key commitment <64 hex>`; after any failure or Ctrl-C
  before that line the new file is removed.
- **`truth`.** For each selected task (default: every task of the
  manifest; a key is needed iff a hidden task of a non-retired manifest is
  selected) runs `truth_table` (the gate) and writes `DIR/<task>.truth.npz`
  with `write_truth`; DIR is created with mode 0700 if absent. Exit 2 if DIR
  holds a `manifest.json` or a task folder (`<label>/task.json`), or lies
  below a directory with a task folder or a suite manifest: truth never goes
  into a release directory (D-162). Exit 2 as well if a key is needed, the
  suite is not a practice suite and `insbench.__version__` differs from the
  definition's `generator` (§14.9.7; the message is that of `build`). Existing
  files need `--overwrite` (exit 1 otherwise). A task that fails the gate gets
  the line `task <label>: SuiteMismatch <kind>` and no file, a file of an
  earlier run for it is deleted, and the command continues; exit 1 if any task
  failed. Prints `<label> ok` per task unless `--quiet`, then `wrote N truth
  tables to DIR`; Ctrl-C keeps the tables already written. `--manifest` names
  the committed manifest (the default is the packaged one).
- **`reveal`** (§14.5, retirement only). `--confirm` must repeat the suite
  name (exit 2 otherwise); needs status `complete` or `retired`. Derives
  $T$ of each chosen hidden task, checks `task_commitment(T)` against the
  manifest (exit 1 on a difference, nothing written), and writes, with
  `O_EXCL` and mode 0600 (an existing file is exit 1), `{"schema":
  "insbench.suite.reveal/1", "suite": ..., "tasks": [{"task", "task_key",
  "task_commitment", "world_attempt"}]}`. It prints
  only `wrote PATH: N task keys`; $K$ is never written.
- **Secrecy rules for every command.** No command prints a seed (open
  seeds included), a key, a task key, an order key or a `Task`. While a key
  is loaded, any exception is reported as one line `insbench suite
  <command>: task <label>: <exception class>` (with the kind for
  `SuiteMismatch`), never its message, and the status is 1; a warning is
  shown by its class only, and `score` shows none. The warning filters stay as
  they are, so `-W error` still turns a warning into a failure. Everything
  that can be refused without the key is refused before it is read.
  `--quiet` leaves only error lines, the manifest line of `verify` and the
  summary.
- **Keys in arguments** (§14.5.7, D-218). `insbench.cli.main` refuses, before
  argparse runs, every argument, value or option name, that holds 32 or more
  consecutive hexadecimal characters, with the fixed text of §14.5.7 and
  without repeating it. Two exceptions: exactly 40
  of them after `--commit`, `--code-url` or `--paper-url` (a git commit), and
  a path whose hexadecimal part exists on disk, except after `--key-env`. A
  new output path with such a name is therefore refused. The commands
  `generate` and `levels` are not scanned.

**Tests.** SUITE-A (`tests/suite/test_build.py`, `test_files.py`,
`test_manifest.py`): on every `suite-tiny` task, open and hidden, levels 0–4:
the file list of the table exactly; columns and dtypes of each frame;
published ids a permutation of $1, \dots, n$, train and test disjoint and
covering it, copies right after their originals with the offset rule,
claim ids $1, \dots, m$, claims per policy equal to `claim_count`,
`test_policies` without a claim field; mapping back through the relabelling
gives the native parts exactly; every number of a hidden `task.json`
recomputed from the published files and its key set exactly the table's;
writing a task twice gives identical files and archives; column digests
unchanged by a CSV round trip; `load_part` of every open tiny task equals
the native part (C1), level 4 included, and a hidden test part loads with
`claim_count is None` and `Null` and `PoissonGLM` predict on it;
`read_truth` refuses each bad array; `scoring_table` rows equal
`test_policies`; the manifest comparison reports a changed integer, a moved
NaN, a swapped row, a missing file and a float moved by $10^{-6}$ relative,
and accepts one moved by $10^{-11}$; another `dgp_seed` raises
`SuiteMismatch("exact")` in the gate; `build --hidden` refuses a complete
manifest, a wrong commitment and another `generator` version; the AST test
on `published_frames` and `task_document`; `read_manifest` prefers
`path`, then the suite directory, then package data; the canonical-bytes
code is pinned by a vector shared with `tests/golden/_golden.py`. CLI
(`tests/suite/test_cli.py`): each command on `suite-tiny` with the practice
key from a file and from a variable; `--help` says "Provisional"; no key
value accepted as an argument; the exit statuses above; no line of any
output contains a key or a hidden seed; a failed `build`, `fetch`, `keygen` or
`reveal` leaves nothing behind; a forged directory whose manifest keeps the
true digests is found, a true one with other compressed bytes is not
reported. Slow (`--runslow`):
`suite-practice` built and verified against its committed manifest (74 s; the
build alone 67 s and 1.07 GB, 10-core Apple laptop, one process); the 48 open tasks of `suite-2027.1` regenerated
against the committed open manifest (package DATA, about 8 min *(prov.)*).

### 14.7 Submission format and validation

Decisions: D-166, D-168 (the bot's checks), D-170 (tracks), D-161 (where
the manifest is read), D-175 (provisional names), D-167 (owner-approved:
the licence of submissions, O7). Interfaces: C1 (`load_part`) and C2
(`TruthTable`) of §14.6. Modules: `insbench/suite/_submission.py`
(package SUBMIT), `insbench/suite/_cli.py` (package CLI).

A submission is data, never code. A participant adds one directory to a
fork and opens a pull request against `main`; the pull request is scored
and closed, never merged (§14.9). The prediction files stay retrievable at
`refs/pull/<N>/head`; `main` does not grow.

**Directory.** Exactly

```text
leaderboard/submissions/<submission_id>/
    submission.json
    <task>.<target>.npy          one per (task, target) that is predicted
```

and nothing else: no subdirectory, every entry a regular file of git mode
`100644`.

- `<submission_id>` matches `^[a-z0-9][a-z0-9-]{2,39}$` (3 to 40
  characters) and is unique within the suite (E404).
- `<task>` is a task label of the suite definition (§14.4), for example
  `L2-H07` or `L4T-O03`.
- `<target>` is `frequency`, `severity` or `pure_premium`.
- The `.npy` files of a directory are at most `3 * n_tasks` (360 for
  `suite-2027.1`), so the directory holds at most `1 + 3 * n_tasks` = 361
  files (E103).

#### 14.7.1 Prediction files

| Property | Rule |
| --- | --- |
| Container | NumPy `.npy` format 1.0 |
| dtype, shape | little-endian float32 (`'<f4'`), C order, shape `(n_test,)`; `n_test` is `rows` of the manifest entry of `<task>/test_policies.csv.gz` (§14.6): 40 000 for every task of `suite-2027.1` |
| Size | exactly $128 + 4\,n_\text{test}$ bytes (160 128 at 40 000) (E302) |
| Header | the first 128 bytes equal `npy_header(n_test)` below, compared byte for byte and never parsed (E303) |
| Rows | by position: row $k$ ($k = 0, \dots, n_\text{test} - 1$) is the policy of row $k$ of `<task>/test_policies.csv.gz`, which is the policy with the $(k+1)$-th smallest published `policy_id` (§14.6: test rows are in ascending published id for hidden tasks; open test parts keep the generator ids, which `Task.split` returns in ascending order). There is no id column |
| Meaning | frequency: expected claims per year of exposure ($\hat\lambda$); severity: expected amount of one claim ($\hat\mu$); pure premium: expected amount per year of exposure ($\widehat{pp}$); the conventions of `Task.evaluate`, `Task.evaluate_severity`, `Task.evaluate_pure_premium` (§10.7) |
| Values | finite (E305); frequency in $[\texttt{float32}(10^{-9}), \texttt{float32}(10^{3})]$, severity and pure premium in $[\texttt{float32}(10^{-6}), \texttt{float32}(10^{12})]$, compared on the stored float32 values (E306). The bounds are the format limits of every task and every rules version |

**The header.** For a length $n$ with $1 \le n < 10^{21}$,

```python
def npy_header(n: int) -> bytes:
    text = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d,), }" % n
    return b"\x93NUMPY\x01\x00\x76\x00" + text.encode("ascii") + b" " * (117 - len(text)) + b"\n"
```

that is: the magic `\x93NUMPY` (6 bytes), the version `\x01\x00`, the
header length 118 as a little-endian uint16 (`\x76\x00`), the dictionary
text ($56 + \text{digits}(n)$ characters), spaces up to byte 126 and a
newline as byte 127. This is exactly what `numpy.save` and
`numpy.lib.format.write_array_header_1_0` write for a `'<f4'` vector of
length $n$ (verified with numpy 2.5.3 for $n$ = 1, 2, 9, 10, 99, 100, 2000,
40 000, 99 999, $10^6$, $10^7$, $10^9$, $10^{12}$, $10^{15}$; numpy pads
the shape for growth to 21 digits, so the header is 128 bytes for every
such $n$). For $n_\text{test} = 40\,000$ the 128 bytes are, in hex:

```text
93 4e 55 4d 50 59 01 00 76 00                      \x93NUMPY, version 1.0, header length 118
7b 27 64 65 73 63 72 27 3a 20 27 3c 66 34 27 2c    {'descr': '<f4',
20 27 66 6f 72 74 72 61 6e 5f 6f 72 64 65 72 27    'fortran_order'
3a 20 46 61 6c 73 65 2c 20 27 73 68 61 70 65 27    : False, 'shape'
3a 20 28 34 30 30 30 30 2c 29 2c 20 7d             : (40000,), }
20 x 56                                            56 spaces (bytes 71-126)
0a                                                 newline (byte 127)
```

**Why the bounds are float32 values.** `float32(1e-9)` and
`float32(1e-6)` are slightly below $10^{-9}$ and $10^{-6}$; a bound on the
float64 decimal would refuse a correctly rounded `1e-9`. `write_predictions`
refuses inputs outside the decimal ranges $[10^{-9}, 10^3]$ and
$[10^{-6}, 10^{12}]$ in float64 and then casts; rounding to float32 is
monotone, so a value it writes is always inside the float32 range that
`read_submission` checks. An input array of dtype float32 is compared with
the float32 images instead, so a float32 model clipped at `1e-9` is accepted
(D-214). Constants in `_submission.py`:
`FREQUENCY_RANGE = (1e-9, 1e3)`, `AMOUNT_RANGE = (1e-6, 1e12)` (decimal,
for messages and the writer) and their float32 images for the reader.

#### 14.7.2 `submission.json`, schema 1

UTF-8, at most 131 072 bytes (E201), one JSON object (E202) with at most 100
nested arrays and objects, the outermost included (E202, `nested too
deeply`; the recursion limit of `json.loads` differs between Python
versions). A complete entry of 360 files needs 50 KB with short metadata and
at most 93 KB (D-214). Parsed by
`json.loads` with an `object_pairs_hook` that refuses duplicate keys and a
`parse_constant` hook that refuses `NaN`, `Infinity` and `-Infinity`
(E202); a byte-order mark is refused (E202). Unknown keys are refused
(E203), every key is required (E204).

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | int | `1` (`bool` is not an int here) |
| `suite` | str | the suite of the leaderboard, `vars.LEADERBOARD_SUITE` (§14.9); `"suite-2027.1"` (E207) |
| `submission_id` | str | equals the directory name (E208) |
| `method` | str | 3 to 80 characters |
| `authors` | list of str | 1 to 20 names, each 1 to 80 characters |
| `team` | str or null | at most 80 characters; one GitHub account per team (§14.8) |
| `description` | str | at most 1 000 characters, plain text; `""` allowed |
| `code_url`, `paper_url` | str or null | matches `^https://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[^\s"'<>]*)?$`, at most 200 characters |
| `track` | str | `"blind"` or `"open"`; `"reference"` only with `allow_reference=True` (§14.8) |
| `declarations` | object | exactly the six keys below (E203, E204) |
| `licence` | str | exactly `"CC0-1.0"` (E210); owner-approved, O7 |
| `packed_with` | str | the insbench version that wrote the files, 1 to 40 characters of `[0-9A-Za-z.+-]`; informational |
| `files` | object | file name → `{"sha256": <64 lower-case hex>, "n": <int>}`, exactly one entry per `.npy` file of the directory (E211); `n` equals $n_\text{test}$ of the task (E205) |

`declarations` (meanings in §14.8):

| Key | Type |
| --- | --- |
| `uses_generator_code` | bool |
| `uses_other_worlds` | bool |
| `uses_open_truth` | bool |
| `uses_external_data` | bool |
| `per_task_manual_tuning` | bool |
| `derived_from` | list of at most 20 distinct submission ids (each matching the id pattern above) |

Type and range violations of any key are E205. `track` `"blind"`
requires `uses_generator_code`, `uses_other_worlds` and `uses_open_truth`
to be `false` (E209).

**Strings.** Every string value (keys, list items and nested values
included) is in Unicode normal form NFC and contains no character of
general category Cc, Cf, Cs, Co or Cn, except U+200C and U+200D between
two letters (category L*) (E206). Lengths are counted in code points after
the NFC check. No e-mail address is collected; the GitHub login comes from
the pull request (§14.9), never from this file.

#### 14.7.3 Completeness

A *cell* of a submission is (suite cell label, target, part) with part
`hidden` or `open`; `suite-2027.1` has 6 × 3 × 2 = 36 cells, 18 of them
hidden. A cell is *present* when the directory holds at least one file of
its tasks and *complete* when it holds the file of every task of that
suite cell and part for that target (12 hidden or 8 open files in
`suite-2027.1`).

- Every present cell is complete (E307). A submission with an incomplete
  cell is rejected as a whole; it is never scored on the worlds it
  happens to contain.
- At least one hidden cell is complete (E308). No target and no suite
  cell is mandatory.
- An open cell is allowed only next to the complete hidden cell of the
  same suite cell and target (E309). Open cells are optional; they buy the
  open-task Scores and the column "open − hidden" (§14.8).
- Sizes: a hidden cell is 12 files, 1.92 MB; the six hidden frequency
  cells are 72 files, 11.5 MB; every cell of every target is 360 files,
  57.6 MB (160 128 bytes per file).

#### 14.7.4 Error codes and messages

`E1xx`-`E3xx` are raised by `read_submission` and are the same locally and
in CI. `E4xx` and `E5xx` are raised by the bot (§14.9) only. `E900` is the
only text that can appear after the master key has been read in a run
(§14.8, §14.9). Every placeholder is a value of the submission, of the
public manifest or definition, of the rules file or of public GitHub
state; **no message depends on secret data** (a truth value, a seed, a
key, a hidden Score), and a test asserts it by generating every message
with two different keys and truths and comparing the texts.

A placeholder that holds a value taken from the submission or from GitHub
(`{name}`, `{key}`, `{value}`, `{dir}`, `{path}`, `{login}`, `{names}`
items) is printed as `show(value)`:

```python
def show(value: object) -> str:
    text = ascii(value)
    return text if len(text) <= 80 else text[:77] + "..."
```

Numbers that the code computes (`{n}`, `{size}`, `{count}`, `{row}`,
`{k}`, `{K}`, `{max}`, `{limit}`) are printed with `str`; a prediction
`{value}` with `repr(float(v))`; `{low}`, `{high}` as the decimal bounds
`1e-9`, `1e3`, `1e-6`, `1e12`; `{date}` as `YYYY-MM-DD` (UTC); `{sha7}` as
the first seven hex digits of the head commit. Problems are collected in
the order of the checks below, at most 20 per submission: the 20th problem
ends the checks. A later check that needs the result of an earlier one that
failed is skipped: after an E202 the other E2xx checks and E304; for a file,
E303, E305 and E306 after E302 (such a file is never read), with only the
first failing one of E303, E305 and E306 reported; E304 is reported beside
them. E3xx are ordered by code, then by file name.

| Code | Raised by | Message |
| --- | --- | --- |
| E101 | `read_submission` | `submission.json is missing` |
| E102 | `read_submission`, `validate` | `unexpected file {name}: a submission holds submission.json and <task>.<target>.npy files of suite {suite}` |
| E103 | `read_submission`, `plan`, `validate` | `{n} files, at most {max} are allowed` |
| E104 | `read_submission`, `validate` | `{name}: not a regular file (git mode {mode})` |
| E105 | `read_submission`, `plan` | `directory name {dir} is not a valid submission id (3-40 characters: lower-case letters, digits, hyphens; first character a letter or digit)` |
| E201 | `read_submission` | `submission.json: {size} bytes, at most 131072 are allowed` |
| E202 | `read_submission` | `submission.json: not a UTF-8 JSON object ({reason})` |
| E203 | `read_submission` | `submission.json: unknown key {key}` |
| E204 | `read_submission` | `submission.json: missing key {key}` |
| E205 | `read_submission` | `submission.json: {key} must be {expected}` |
| E206 | `read_submission` | `submission.json: {key} contains a character that is not allowed (U+{codepoint:04X} at position {position})` |
| E207 | `read_submission` | `submission.json: suite is {value}, this leaderboard scores {suite}` |
| E208 | `read_submission` | `submission.json: submission_id {value} differs from the directory name {dir}` |
| E209 | `read_submission` | `submission.json: track "blind" requires uses_generator_code, uses_other_worlds and uses_open_truth to be false` |
| E210 | `read_submission` | `submission.json: licence must be "CC0-1.0" (see the rules)` |
| E211 | `read_submission` | `submission.json: files does not match the directory ({name})` |
| E302 | `read_submission` | `{name}: {size} bytes, expected {expected} (128-byte header and 4 bytes for each of {n} test policies)` |
| E303 | `read_submission` | `{name}: the header is not that of a little-endian float32 vector of length {n}; write the file with insbench suite pack or write_predictions` |
| E304 | `read_submission` | `{name}: SHA-256 differs from submission.json` |
| E305 | `read_submission` | `{name}: {count} of {n} values are NaN or infinite (first at row {row})` |
| E306 | `read_submission` | `{name}: {count} of {n} values are outside [{low}, {high}] (first at row {row}: {value})` |
| E307 | `read_submission` | `cell {cell}, {target}, {part} tasks: {k} of {K} are present; a cell needs all of them (missing: {names})` |
| E308 | `read_submission` | `no complete hidden cell: predict every hidden task of at least one cell for at least one target` |
| E309 | `read_submission` | `cell {cell}, {target}: open-task predictions without the hidden cell` |
| E401 | `plan` | `the pull request changes files outside leaderboard/submissions/{id}/ (first: {path}); a submission pull request adds one directory and nothing else` |
| E402 | `plan` | `the pull request adds {n} submission directories; one pull request is one submission` |
| E403 | `plan` | `{path} is {status}; a submission only adds files` |
| E404 | `plan` | `submission id {id} already has a result in {suite}; choose another id` |
| E405 | `validate` | `the prediction files are identical to those of result {id}` |
| E499 | `plan`, `validate`, `reserve` | `the pull request could not be read; push a new commit to try again` |
| E501 | `plan`, `reserve` | `account {login} has {k} scored submissions in the last 90 days (limit {limit}); the next slot opens on {date}` |
| E502 | `plan`, `reserve` | `the limit of {limit} scored submissions per UTC day over all accounts is reached; this pull request stays in the queue` |
| E503 | `plan` | `account {login} has {k} rejected submissions in the last 7 days (limit {limit}); the queue reopens for it on {date}` |
| E504 | `plan` | (check) `no completed Submission check run of this pull request's author and head repository exists for commit {sha7}; if it waits for approval, a maintainer has to approve the run` |
| E504 | `plan` | (age) `account {login} was created less than {days} days before this pull request; a maintainer has to add the label leaderboard:allow-new-account` |
| E900 | `score`, `record` | `internal scoring error in run {run_id}; nothing was scored and no quota was used. The maintainers see this run` |

- `{part}` is `hidden` or `open`; `{cell}` is the suite cell label
  (`L4` and `L4T` are distinct cells); `{names}` lists the missing file
  names in label order, `show` applied to the joined list.
- `{expected}` of E205 is a fixed phrase per key: `an integer equal to
  1`, `a string of 3-80 characters`, `a list of 1-20 names of 1-80
  characters`, `null or a string of at most 80 characters`, `a string of
  at most 1000 characters`, `null or an https URL of at most 200
  characters`, `"blind" or "open"`, `true or false`, `a list of at most 20
  distinct submission ids`, `the number of test policies of the task`, `a
  version string`, `a submission id (3-40 characters: lower-case letters,
  digits, hyphens; first character a letter or digit)`, `an object`, `64
  lower-case hexadecimal digits`; with `allow_reference=True` the track phrase
  is `"blind", "open" or "reference"`. `{key}` names the key with its path
  (`declarations.uses_open_truth`, `files.L2-H07.frequency.npy.n`,
  `authors[1]`, counted from 0).
- `suite` and `licence` are judged by value only: anything else is E207 or
  E210, never E205.
- E206 checks keys and values in document order; `{position}` counts code
  points from 1; in a string that is not NFC it is the last character of the
  shortest prefix that is not NFC. The Unicode tables are those of the running
  Python: the scoring Python decides.
- E104: the git mode is read with `lstat` (`100755` for an executable file,
  `120000` for a link, `040000` for a directory). A link is never followed. A
  mapping source has no E104.
- The bot does not transfer a file of 204,800 bytes (200 × 1024) or more
  (§14.9.2), so its size is not known: E201 and E302 then print `at least
  204800 bytes` in place of `{size} bytes`.
- E504 has two reasons, (check) and (age). Both are examined, and the comment
  names every one that holds; the event has the code once.
- `{reason}` of E202 is one of `not UTF-8`, `byte-order mark`, `invalid
  JSON at line {line} column {column}`, `duplicate key {key}`, `NaN or
  Infinity`, `not an object`, `nested too deeply`.
- E106 to E199, E212 to E299, E301, E310 to E399, E406 to E498, E505 to
  E899 are unused. E406 of the design is withdrawn: the job `reserve`
  closes the pull request before scoring, so its head cannot move during
  scoring (D-168).
- Outcome of each code: E1xx-E4xx and E499 reject (terminal for the head
  commit, §14.9); E501-E504 defer (the pull request stays queued); E900
  voids (non-counting, the pull request is reopened).

#### 14.7.5 Writing and reading (library)

In `insbench/suite/_submission.py`. The three functions below and
`score_submission` (§14.8) are re-exported from `insbench.suite` and are
in its `__all__` (provisional, D-175); the types that their signatures
name are importable from `insbench.suite` but are not in its `__all__`
(§14.10.4).

```python
class Problem(NamedTuple):
    code: str                    # "E101" ... "E309"
    message: str                 # the exact text of §14.7.4

class SubmissionError(ValueError):
    problems: tuple[Problem, ...]          # 1 to 20, in check order; str() is one line per problem: "<code> <message>"

@dataclass(frozen=True, eq=False)          # equality is identity: it holds arrays
class Submission:
    suite: str
    submission_id: str
    metadata: Mapping[str, object]         # submission.json as parsed, without "schema" and "files"
    files: Mapping[str, NDArray[np.float32]]    # file name -> read-only (n_test,) vector, in sorted name order
    files_sha256: str                      # SHA-256 hex of the lines "<name> <sha256>\n", sorted by name
    cells: Mapping[str, Mapping[str, frozenset[str]]]   # target -> cell label -> parts present ("hidden", "open")

def write_predictions(directory: str | os.PathLike[str], task: str | TaskSpec, target: str, *,
                      policy_id: npt.ArrayLike, prediction: npt.ArrayLike,
                      suite: str = "suite-2027.1",
                      suite_dir: str | os.PathLike[str] | None = None) -> pathlib.Path

def finalize_submission(directory: str | os.PathLike[str], *, suite: str, submission_id: str,
                        method: str, authors: Sequence[str], track: str,
                        declarations: Mapping[str, bool | Sequence[str]], licence: str,
                        description: str = "", team: str | None = None,
                        code_url: str | None = None, paper_url: str | None = None,
                        suite_dir: str | os.PathLike[str] | None = None) -> pathlib.Path

def read_submission(source: str | os.PathLike[str] | Mapping[str, bytes], manifest: Manifest, *,
                    allow_reference: bool = False, directory_name: str | None = None) -> Submission
```

`directory_name` is for a mapping source only (`TypeError` with a path):
without it E105 and E208 are skipped, so the bot always passes it.

`Manifest` is the manifest type of §14.6; `TaskSpec` that of §14.4.

**Where the manifest comes from** (D-161). `write_predictions`,
`finalize_submission` and the commands below read `manifest.json` from
`suite_dir` (a fetched suite directory, §14.6) when it is given and holds
one, else from the package data of the installed insbench
(`insbench/suite/data/<suite>/manifest.json`). The bot passes the manifest
committed on `main` (§14.9). A manifest with `status` `open-only` has no
hidden entries; writing a hidden task against it raises `ValueError`
(`task L2-H07 is not in the manifest of suite-2027.1 (status open-only);
pass suite_dir= of the fetched suite or install a release that contains
the complete manifest`).

**`write_predictions`.** `task` is a label or a `TaskSpec` of the suite
(then `suite` is `task.suite`); `target` one of the three targets. In
order, each failure a `ValueError` whose message names the task, the
target and the rule (and no truth, which it does not have):

1. `policy_id` is a 1-d integer array of $n_\text{test}$ distinct values;
   sorted ascending, its exact column digest (§14.6, the digest of
   `insbench/_digest.py`) equals the digest that the manifest records for
   the column `policy_id` of `<task>/test_policies.csv.gz`;
2. `prediction` is a 1-d real array of the same length, finite, inside
   the decimal range of the target in float64;
3. the predictions are reordered by ascending `policy_id`, cast to
   `'<f4'`, and the float32 range is re-checked;
4. the file `<directory>/<task>.<target>.npy` is written atomically
   (temporary file in the same directory, `os.replace`) as
   `npy_header(n_test)` followed by `array.astype('<f4').tobytes()`; the
   directory is created if missing. Returns the path.

So alignment by id happens on the participant's machine; the committed
file needs no ids.

**`finalize_submission`** writes `<directory>/submission.json`: the keys
of §14.7.2 in the order of its table, `schema` 1, `packed_with` =
`insbench.__version__`, `files` computed from the `.npy` files present
(SHA-256 of the bytes, `n` from the size), indented by 2 spaces,
`ensure_ascii=False`, a final newline, written atomically. `declarations`
must hold exactly the six keys (`ValueError` naming the missing or extra
ones); `licence` has no default, so the grant of §14.8 is an act of the
submitter. It then calls `read_submission` on the directory and raises
its `SubmissionError` if the result is not valid. Returns the path.

**`read_submission`** applies every rule of §14.7.1-§14.7.4 numbered E1xx
to E3xx, using the manifest and the suite definition only, and returns a
`Submission` or raises `SubmissionError`. `source` is a directory or a
mapping file name → bytes (what the bot holds; names are compared as
exact strings with the expected set derived from the manifest). The
prediction arrays are made by
`numpy.frombuffer(data, dtype="<f4", offset=128)` after the size and
header checks, then `setflags(write=False)`. The function never calls
`numpy.load`, `pickle`, `zipfile`, `ast.literal_eval` or `eval`, and it
raises nothing but `SubmissionError` on any byte input (a hypothesis
test). `allow_reference=True` admits `track` `"reference"` (the bot's
mode `reference`, §14.9).

#### 14.7.6 Commands

Provisional with the namespace (D-175); `--help` of each says so. Exit
status 0 success, 1 cannot read (missing path, I/O error), 2 invalid
input or bad arguments, 3 E900 (`score` only), as in `insbench/cli.py`.
No command accepts a key as an argument value (D-165).

```text
insbench suite pack     --from-csv CSVDIR --out SUBDIR [--suite NAME] [--suite-dir DIR]
insbench suite finalize SUBDIR --licence CC0-1.0 [--id ID] [--method TEXT]
                        [--author NAME ...] [--track blind|open]
                        [--declare KEY=BOOL ...] [--derived-from [ID ...]] [--team TEXT]
                        [--description TEXT] [--code-url URL] [--paper-url URL]
                        [--suite NAME] [--suite-dir DIR]
insbench suite check-submission SUBDIR [--suite NAME] [--suite-dir DIR] [--score-open] [--json]
insbench suite score    SUBDIR --out FILE [--part open|hidden|both] [--suite NAME] [--suite-dir DIR]
                        [--key-file PATH | --key-env NAME]
```

- `--suite` defaults to `suite-2027.1`.
- An `open-only` manifest has no hidden task: `finalize`,
  `check-submission` and `score` refuse it (exit 2) with a message that names
  `--suite-dir`; `pack` does so when it meets a file of a task that the
  manifest does not list.
- `pack` reads `CSVDIR/<task>.<target>.csv` or `.csv.gz` with exactly the
  columns `policy_id,prediction` (for users of R and other tools) and calls
  `write_predictions` for each; a file with another name is an error
  (exit 2). It writes every file or none, and never `submission.json`.
- `finalize` writes or refreshes `submission.json` through
  `finalize_submission`. The first call needs `--id`, `--method`, `--author`
  (once per author), `--track` and every one of the five boolean declarations
  once with `--declare KEY=true|false` (exit 2 naming the missing ones
  otherwise); on a refresh, values not given are kept from the existing file.
  `''` removes `--team`, `--code-url` or `--paper-url`; `--derived-from`
  without an ID means none. `--licence` is required at every call.
- `check-submission` runs `read_submission` and prints one line per
  problem (`<code> <message>`) and exits 2, or prints `valid: <k> files,
  cells <list>` and exits 0. With `--score-open` it regenerates the open
  tasks whose files are present (`open_task`, the split of §14.4,
  `scoring_table` of SUITE-A) and prints their Scores per world and per
  cell, rounded as §14.8; this is the number the leaderboard will show,
  and a row-order mistake shows here as a Score near or below 0. `--json`
  prints one JSON object instead (`{"valid": bool, "problems": [[code,
  message], ...], "open": {...}}`).
- `score` (maintainer) writes the `scores` block of the result record
  (§14.9) to FILE, a new file: an existing one is exit 1 and never replaced.
  `--part hidden` and `both` (default) need the key (`--key-file` or
  `--key-env`), regenerate the hidden tasks and apply the truth gate (D-162,
  §14.6); `--part open` needs none. Hidden tasks of a suite that is not a
  practice suite need the generator version of its definition (exit 2
  otherwise, §14.9.7). Exit 3 prints only the E900 text; its run id is the
  variable `GITHUB_RUN_ID` if that is 1-20 digits, else `local`.

### 14.8 Scoring, rules 2027.1-r1 and tracks

Decisions: D-167 (owner-approved: rules `2027.1-r1` as drafted, O7),
D-170 (tracks, reference rows, the mark), D-168 (quotas and accounts),
D-162 (the truth gate before any Score), D-158 (cells and worlds).
Interface: C2 (`TruthTable`, `task_score`, `score_submission`). Module:
`insbench/suite/_scoring.py` (package SUBMIT); the rules files
`leaderboard/rules/<suite>.json` (package LB).

#### 14.8.1 The number per task

Per task and target the leaderboard computes the Score of §8.2 and §10.7
and nothing else. It never builds a `Report`; it calls the helpers of
`insbench.metrics` directly: `_excess` and `_best_constant` for the
frequency, `_tweedie_excess` and the clipped best constant of §10.7 for
severity and pure premium. With the truth table of the task (C2:
`policy_id`, clean `exposure` $e$, `lambda_true` $\lambda$, `mu_true`,
`pp_true`, rows in the published test order) and the prediction $\hat t$
(the float32 file converted to float64):

| Target | Truth $t$ | Weight $w$ | Tweedie power $p$ |
| --- | --- | --- | --- |
| `frequency` | $\lambda$ | $e$ | 1 (Poisson, §8.1) |
| `severity` | `mu_true` | $e\lambda$ | 2 (gamma) |
| `pure_premium` | `pp_true` | $e$ | `rules.pure_premium_power` = 1.5 |

$$
\text{Excess}(\hat t) = \frac{\sum_i w_i D_p(t_i, \hat t_i)}{\sum_i w_i},
\qquad
c^* = \operatorname{clip}\Big(\frac{\sum_i w_i t_i}{\sum_i w_i},\ \min t,\ \max t\Big),
\qquad
S = 1 - \frac{\text{Excess}(\hat t)}{\text{Excess}(c^*)} ,
$$

with $D_p$ of §10.7 ($D_1 = 2h$ of §8.1 for the frequency). $S$ equals
`Report.score` of `Task.evaluate*` on the same part to $10^{-12}$
absolute (a test on regenerated open tasks of `suite-tiny` at levels 0-4,
and a design probe, which found the difference 0.0).

```python
def task_score(prediction: npt.ArrayLike, truth: TruthTable, target: str, *,
               power: float = 1.5) -> float
```

`prediction` must be 1-d, of the length of `truth.policy_id`, finite and
positive; `target` one of the three; `power` a real number in $(1, 2)$
(read only for `pure_premium`). A violation raises `ValueError` whose text
names the rule and holds no value. For predictions inside the format
ranges of §14.7.1 and a truth that passed `read_truth` (finite, positive)
every term is finite in float64, so `task_score` is a total function on
validated input: the participant cannot choose a prediction that makes
scoring fail, and an E900 carries no information about the truth
(hypothesis test: predictions at the range limits against truths from
$10^{-12}$ to $10^{12}$ give a finite Score and no warning). If
$\text{Excess}(c^*) = 0$ (§8.2: impossible for a task that passed the
truth gate) `task_score` returns NaN and `score_submission` raises
`ValueError("a task Score is undefined")`.

**Never computed or returned** for a hidden task, by any code path of the
leaderboard (each returns truth or test claims exactly): the
per-world Score, `excess`, `best_constant_excess`, `best_constant`,
`observed_deviance`, `oracle_observed_deviance`, `gini`, `oracle_gini`,
`gini_ratio`, `calibration` (`overall`, `by_decile`, `exposure_share`,
`max_abs_log_ratio`), `n_claims`, `total_exposure`. A test asserts that
the `scores` block of a record holds exactly the keys of §14.9.4.

#### 14.8.2 Aggregation per cell

For a cell (suite cell label $c$, target, part) with worlds
$w = 1, \dots, H$ ($H$ = 12 hidden, 8 open in `suite-2027.1`) in label
order and task Scores $S_w$:

$$
S^+_w = \max(S_w, \texttt{floor}),
\qquad
m_c = \frac{1}{H}\sum_{w=1}^{H} S^+_w,
\qquad
s_c = \sqrt{\frac{1}{H - 1}\sum_{w=1}^{H} (S^+_w - m_c)^2},
\qquad
n_\text{floored} = \#\{w : S_w < \texttt{floor}\},
$$

with `floor` = 0 (rules `2027.1-r1`). Sums use `math.fsum`. $s_c$ is the
spread over worlds, not a standard error; it is 0.0 for $H = 1$ (the practice
suites). Published:

| Part | `mean` | `sd` | `n_worlds` | `n_floored` | `per_world` |
| --- | --- | --- | --- | --- | --- |
| hidden | $m_c$ to 0.01 | $s_c$ to 0.01 | $H$ | $n_\text{floored}$ | never |
| open | $m_c$ to 0.0001 | $s_c$ to 0.0001 | $H$ | $n_\text{floored}$ | task label → $S_w$ unfloored, to 0.0001 |

**Rounding.** To $d$ decimals by decimal half-even on the exact binary
value: `float(Decimal(x).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_EVEN))`
with `Decimal(x)` the exact value of the float (not `Decimal(repr(x))`);
this equals Python's `round(x, d)` (a test over $10^5$ random floats and
the ties $k/200$). A negative zero is written as `0.0`. Hidden numbers are
rounded once, in the `score` step, from the unrounded $m_c$ and $s_c$;
no unrounded hidden number leaves that step (§14.9).

```python
@dataclass(frozen=True)
class Rules:
    version: str = "2027.1-r1"
    floor: float = 0.0
    hidden_decimals: int = 2
    open_decimals: int = 4
    pure_premium_power: float = 1.5

RULES: Mapping[str, Rules] = MappingProxyType({"2027.1-r1": Rules()})

@dataclass(frozen=True)
class CellScore:
    mean: float
    sd: float
    n_worlds: int
    n_floored: int
    per_world: Mapping[str, float] | None      # open part: task label -> rounded Score; None for hidden

def score_submission(submission: Submission, manifest: Manifest, truth: TruthSource, *,
                     part: Literal["hidden", "open"], rules: Rules = Rules()
                     ) -> dict[str, dict[str, CellScore]]       # target -> cell label -> cell
```

`score_submission` scores every complete cell of `part` present in the
submission (§14.7.3): for each target in the order `frequency`,
`severity`, `pure_premium` and each cell label in definition order, it
calls `truth(task)` for every task of the cell (`TruthSource`, C2), checks
that the length of the truth table equals the file length, that its
`policy_id` ascends strictly and that its exact digest is that of the test
policies of the task in the manifest (every task of `suite-2027.1` has 40,000
test rows, so the length alone cannot tell two tasks apart), that the Score is
finite (else `ValueError`, without a value), and aggregates as above. The result has one key per
target present and, inside, one key per cell label present (`"L4"` and
`"L4T"` are distinct keys); absent cells are absent, never zero.
Any exception inside `score_submission` with `part="hidden"` is mapped by
the caller to E900 (§14.9).

#### 14.8.3 What the table shows

- **Per target one table**, frequency first; columns are the six suite
  cells `L0`, `L1`, `L2`, `L3`, `L4`, `L4T` with the hidden `mean ± sd`,
  an asterisk and the count when `n_floored` > 0, and the mark
  `family-informative` (§14.3) on the header of each marked cell. Every entry
  is in every table; a cell that it does not enter shows a dash.
- **Sort key** (frequency table): the mean of the six published hidden
  frequency cell means, computed exactly as $\big(\sum_c 100\,m_c\big)/6$
  over the integer hundredths, so its values are multiples of $0.01/6$;
  displayed to three decimals and labelled "sort key", not "Score". Rows
  with all six hidden frequency cells are ranked by it, descending, with
  competition ranks ("1, 2, 2, 4"); among equal keys the earlier
  `scored_at` (of the revision shown) comes first. Rows that lack any of the
  six (cells not entered) have no sort key and no rank and are listed after the ranked
  rows, by the number of hidden frequency cells entered (descending), then
  `scored_at`. The severity and pure-premium tables are ordered by the same
  rule applied to their own six hidden cell means and show no rank.
- **No number across targets** and no overall Score: the three targets
  are never averaged or combined (the overview: Scores are not
  comparable across levels or targets). No Ladder release rule.
- **Per-cell views** sort by that cell's hidden mean; rows without the
  cell come last.
- **Open columns**: "open" is the mean of the open cell means present;
  "open − hidden" is the mean over the cells that have both parts of
  $g_c = m_c^\text{open} - m_c^\text{hidden}$, shown with the standard
  error $\sqrt{\sum_c (s_c^{\text{open}\,2}/8 + s_c^{\text{hidden}\,2}/12)}/k$
  over the $k$ such cells; all three to 0.01. The numbers 8 and 12 are the
  `n_worlds` of the cells; the standard error is left out when one of them
  has a single world (practice suites). It is the transfer check from open to
  hidden worlds.
- **Reference rows** (records of kind `reference`, §14.9.4) are interleaved
  by sort key, marked "ref", and not ranked.
- **Reading rules** printed under the tables: Score 1 is the oracle, 0
  the best constant; the floor; the grid; $s_c$ is a spread over worlds
  and the standard error of $m_c$ is about $s_c/\sqrt{12}$, while two
  entries share their worlds, so their difference is more precise than
  the two spreads suggest (sd of paired differences per cell: the baseline
  results, D-182); differences of 0.01-0.02 are not evidence (§14.8.7).
- **The floor biases the mean upward** for a model whose world Scores lie
  near or below 0: for world Scores $\sim N(m, s^2)$ the published mean is
  $s\,\varphi(m/s) + m\,\Phi(m/s) \ge \max(m, 0)$, for example 0.0115 at
  $m = -0.02$, $s = 0.05$. This matters for severity and pure
  premium cells; `n_floored` is printed next to every such mean.

#### 14.8.4 Tracks and declarations

`track` is declared in `submission.json` and shown in a column headed
"declared track"; declarations cannot be verified without the code and
are not enforced (D-170).

| Track | Who | Condition |
| --- | --- | --- |
| `blind` | participants | `uses_generator_code`, `uses_other_worlds` and `uses_open_truth` all `false` (E209) |
| `open` | participants | none |
| `reference` | maintainers | pull request with the label `leaderboard:reference` by an account with `author_association` `OWNER`, `MEMBER` or `COLLABORATOR`, scored in mode `reference` (§14.9); outside the quotas |

The declarations, as the rules page states them:

| Key | `true` means |
| --- | --- |
| `uses_generator_code` | the code, the specification or the documentation of the generator of insbench (worlds, portfolios, claims, observation layer; spec §1-§14) informed the predictions, the features, the model structure or the priors. Loading files with `load_part`, writing with `write_predictions`, scoring open tasks, and fitting the classes of `insbench.baselines` as published are not such use |
| `uses_other_worlds` | fitted state from data of any world other than the task's own training part enters the predictions of a task: parameters, priors, embeddings, pre-training or tuning on other tasks' files or on worlds generated with insbench. Choosing the method and its fixed settings while looking at one's own Scores on open tasks is not such use (D-170) |
| `uses_open_truth` | the per-policy truth (`truth.csv.gz`: `lambda_true`, `mu_true`, `pp_true`) or the card (`card.json`) of an open task was used as model input or training target |
| `uses_external_data` | data other than the published files of the suite (real portfolios included) were used |
| `per_task_manual_tuning` | settings were chosen by hand per task after looking at that task's data |
| `derived_from` | the predictions use predictions of the listed entries (averages, blends, edits) |

- The site shows the badge "derived" when `derived_from` is not empty: what the
  submitter declares. The badge "similar" is what copy detection finds: the
  record has `derived_auto` (§14.9.6). Neither is an accusation, and equal or
  nearly equal models earn "similar" honestly.
- Reference rows (D-170): `baseline-null`, `baseline-glm`, `baseline-gam`,
  `baseline-lightgbm`, `baseline-glmm`, `family-prior`, `family-dictionary`,
  all made by `leaderboard/baselines/run.py` from the published files; the two
  family rows also use the generator code, which is their point (§14.3).
  `baseline-null` and `baseline-glm` predict frequency, severity and pure
  premium (the pure premium of the GLM is the product of its two predictions),
  `baseline-lightgbm` frequency (`LightGBMPoisson`) and pure premium
  (`LightGBMTweedie`), the other four frequency only. Each row covers all six
  cells of its targets. Every model has the library defaults, also for the
  columns: at levels 3 and 4 the GLM and the GAM fit one coefficient per
  vehicle model and postcode, and at levels 0 to 2 `baseline-glmm` equals
  `baseline-glm` up to rounding. The runner: §14.14 and
  `leaderboard/baselines/README.md` (D-182, D-225).
- **The mark** `family-informative` is defined in §14.3 (rules R-FR1 and
  R-FR2 of D-173). It is stored in `leaderboard/rules/<suite>.json` under
  `cells.<label>.family_informative` (D-170), set once from the
  confirmation run of D-174 before the leaderboard opens (runbook step 25)
  and
  never changed for the suite; `null` means "not yet decided" and is
  shown as "mark pending".

#### 14.8.5 Accounts and quotas

Identity is the pull request's author as the API reports it to the
trusted workflow: `user.id` (numeric, stable under renames), with
`user.login` for display; never the commit author, never a field of
`submission.json`. One GitHub account per team. All counts are scoped to
the suite of the run and read from the event files of the ledger
(§14.9.3); sweeps are serial (one concurrency group), so a count and the
decision that uses it cannot race.

| Code | Rule (`2027.1-r1`) | Counted events | Outcome |
| --- | --- | --- | --- |
| E501 | at most 3 scored submissions per account in any window of 90 × 86 400 s | `reserved` events of the account in mode `sweep` that have no `void` event for the same pull request, head, run and attempt, with `at` in the window | deferred: of the account's pull requests the one with the earliest place in the queue (§14.9.2) is looked at first when a slot opens |
| E502 | at most 3 scored submissions per UTC day over all accounts *(prov.)* | the same events of all accounts with `at` in the current UTC day | deferred to the next UTC day |
| E503 | at most 10 rejected submissions per account in any window of 7 × 86 400 s | `rejected` events of the account in mode `sweep` (E1xx-E4xx, E499) | deferred until fewer than 10 are in the window; the files of the pull request are not listed |
| E504 (age) | the account was created at least 30 days *(prov.)* before the pull request was opened, or the pull request carries the label `leaderboard:allow-new-account` | `GET /users/{login}` → `created_at` | deferred until a maintainer adds the label |

- An event is in a window of D days while less than D × 86 400 s have
  passed since its `at`. The date in the message of E501 and E503 is the day
  on which the count falls below the limit.
- A reservation counts from the moment the job `reserve` writes it, before
  any Score exists. A `void` reservation (E900) does not count.
  Withdrawn results keep counting (a probe cannot be erased by
  withdrawing it). Reference rows and rescoring runs count against
  nothing.
- E501, E502, E503 and E504 defer; they never reject, so the participant need
  not push again.
- E503 is asked before anything else, and the rejections that the same run of
  `plan` has already decided count. The author hears of it only if there is a
  check run for the head commit, because nothing else shows, without a list of
  the files, that the pull request is a submission. `validate` rejects after
  `plan` has chosen, so one run can take an account beyond 10 (D-223).
- If the account's creation date cannot be read (API error), the label is
  required.
- Results and prediction files of every scored entry are public, so every
  reader holds every (prediction, result) pair: E502, not E501, is the
  bound on what any actor can learn (§14.8.7).

**Rules file** `leaderboard/rules/<suite>.json` (one for `suite-2027.1` and
one for `suite-practice`; the rehearsal makes that of `suite-tiny` from the
latter, §14.9.12), read by every step of the pipeline but `truth`, and by
`build_site`; canonical JSON, schema 1:

```json
{"schema": 1, "suite": "suite-2027.1", "rules": "2027.1-r1", "licence": "CC0-1.0",
 "quotas": {"scored_per_account": 3, "scored_window_days": 90, "scored_per_utc_day": 3,
            "rejected_per_account": 10, "rejected_window_days": 7},
 "account_min_age_days": 30, "stale_days": 30, "max_candidates_per_sweep": 20,
 "comment_max_chars": 20000,
 "link_hosts": ["arxiv.org", "codeberg.org", "doi.org", "github.com", "gitlab.com", "osf.io", "zenodo.org"],
 "cells": {"L0": {"family_informative": null}, "L1": {"family_informative": null},
           "L2": {"family_informative": null}, "L3": {"family_informative": null},
           "L4": {"family_informative": null}, "L4T": {"family_informative": null}}}
```

`scored_per_utc_day`, `account_min_age_days`, `stale_days`,
`comment_max_chars` and `link_hosts` are *(prov.)*; the other numbers are
the owner-approved rules (O7). The practice files carry the same values
and `false` marks. `rules` must name an entry of `RULES` (§14.8.2) and
`licence` must be `"CC0-1.0"` (a test).

#### 14.8.6 Rules versions

A rules version is `<suite year>.<suite number>-r<k>`; `2027.1-r1` is
owner-approved (O7); a new version is an owner decision.

- Any change of a field of `Rules` (floor, decimals, power) makes a new entry
  `RULES["2027.1-r2"]`; `RULES["2027.1-r1"]` is kept. Switching the rules file
  to `r2` requires a run of `leaderboard-score.yml` in mode `rescore`
  (§14.9.2), which writes for every result of the suite, but the withdrawn ones
  and those named in `LB_SKIP`, a new revision `<submission_id>.r<K+1>.json`
  with `"supersedes": K` under the new rules. Records of `r1` are kept; the
  site shows the highest revision of each submission with a footnote naming the
  rules of each revision.
- A change of the rules file alone (quotas, account age, stale days,
  candidates, link hosts) also takes a new version string, whose `Rules`
  entry equals the previous one field by field; it needs no rescore. The
  one exception is the single write of `cells.<label>.family_informative`
  from `null` (§14.3.6), which is not a change of the rules.
- Each record names the rules under which it was scored
  (`scorer.rules`).
- A rescore under changed rules gives one more view of every stored
  submission at once; the analysis of §14.8.7 counts it as one scored
  submission per stored entry. The grid offset never changes.

#### 14.8.7 Probing analysis

The threat: the hidden truth is about $72 \times 40\,000 \times 2 =
5\,760\,000$ unknowns ($\lambda$ and $\mu$ per test policy; 480 000
policies per hidden cell), and Excess is affine in $e_i\lambda_i$ with a
regressor the submitter chooses, strictly convex, noise-free and unbounded
below (spec §8.1-§8.2). With full-precision per-world Scores,
$n_\text{test} + 2$ submissions give one world's $e_i\lambda_i$ exactly,
and one `calibration.by_decile` gives one policy's $\lambda$; without a
floor, a 1 % block of predictions multiplied by $e^{20}$ gives a Score of
about $-2 \cdot 10^7$ and, through a Score printed to 0.01, that block's
$\sum e\lambda$ to 0.5-0.7 % (probe A: a synthetic model, measured at
$n_\text{test}$ = 40 000). Rounding alone bounds nothing:
precision is bought with magnitude.

| Defence | What it stops | Numbers |
| --- | --- | --- |
| Score only (§14.8.1) | every `Report` field that returns the truth, its scale or test claims exactly | §14.8.1 |
| Floor at 0 per world | amplification: a probed world must stay above 0 to say anything, so a block of share $\varphi$ can be scaled only by $e^a$ with $\varphi(e^a - 1 - a) \le 0.17$; one world can no longer decide a mean | relative error of the block's $\sum e\lambda$ from one submission $\approx 0.0033/(\varphi a)$: ±11 % at $\varphi$ = 1 %, ±2.3 % at 10 %, ±0.9 % at 50 %, ±0.61 % for the whole world (probe A) |
| Whole cells (E307) | shrinking the average to one world | one world enters $m_c$ with weight $1/12$: resolution $0.01 \times 12 = 0.12$ through the mean; at best $0.01\sqrt{12} = 0.035$ through $s_c$, by flooring the other eleven worlds on purpose |
| Grid 0.01 for $m_c$ and $s_c$ | fine reading of a cell | at most $\log_2(101 \cdot 53 \cdot 13) = 16.09$ bits per hidden cell (mean, sd at most $\sqrt{12/44} = 0.52$, $n_\text{floored}$), 289.6 bits per submission over 18 hidden cells; the grid is the smallest power of ten not below the noise of a difference of two 12-world means, $0.01\sqrt2/\sqrt{12} = 0.0041$ |
| One-policy probes | — | doubling one prediction moves a world's Score by about $2 \cdot 10^{-5}$ (median; at most $7.1 \cdot 10^{-4}$), 50 to 1 700 times below 0.035 (probe A; probe B with fitted models: $2.1$-$2.4 \cdot 10^{-5}$, at most $3.5 \cdot 10^{-4}$) |
| Quotas E501, E502 | the number of queries. Dithering (placing a cell mean on a rounding boundary) and the floor used as a comparator ($n_\text{floored}$ of a cell in which one world is probed is the sign of that world's Score) each return a bit per scored submission whatever the grid; only the count of scored submissions bounds them | constructively 1 to $\log_2 13 = 3.70$ exact bits per hidden cell and scored submission, all 18 cells in parallel |
| Validation without the key; E900 constant | side channels through messages and timing (§14.9.11) | the scoring time is the regeneration of the queued cells and does not depend on the submission (1.2 ms per file) |

What exact knowledge is worth (probe B: level 2, tuning world `dgp_seed` 41,
`seed` 42, 200 000 policies, fitted models; gain on one world's Score):
the world total +0.0002 to +0.0005; the deciles of the model's own
prediction +0.026 (`PoissonGLM`, Score 0.691) and +0.0039
(`LightGBMPoisson`, Score 0.900); the 90 one-way totals of the ten
non-`aux` test columns to ±2 %, by raking, +0.048 (285 bits) and +0.0095
(197 bits); to ±1 % +0.054 (375 bits) and +0.0128 (287 bits).

Selection: choosing the best of $k$ candidate models by their hidden
cell means gains about $\sigma_c\,\mathbb E[\max_k Z]$ on a cell mean,
with $Z$ standard normal and $\sigma_c$ the part of a candidate's hidden
cell mean that its open-cell mean does not predict, $\sigma_c$ = 0.0038
to 0.0058 *(prov.: $0.0131/\sqrt{12}$ from D-098 and $0.02/\sqrt{12}$ from
the overview; not measured for pairs of real models)*;
$\mathbb E[\max_k Z]$ = 0.846, 1.629, 2.470, 3.267 for $k$ = 3, 12, 90,
1 095 (independent candidates: an upper bound).

At the quotas of `2027.1-r1` (E502 = 3 a day, *(prov.)*):

| Actor | Scored submissions | Selection gain on a cell mean | Exact bits per hidden cell through the floor | Probing gain on a cell mean |
| --- | --- | --- | --- | --- |
| one account, 90 days | 3 | 0.003-0.005 | ≤ 11 | ≤ 0.0003 (`LightGBMPoisson`, $0.0039/12$) to 0.002 (`PoissonGLM`, $0.026/12$): less than one world's deciles |
| one account, one year | 12 | 0.006-0.009 | ≤ 44 | ≤ 0.002: about one world's deciles |
| every scored slot of a month (about 30 colluding accounts) | 90 | 0.009-0.014 | ≤ 333 | about 0.001 (`LightGBMPoisson`: 1.7 worlds to ±2 %) to 0.005 (`PoissonGLM`: 1.2 worlds) |
| every scored slot of a year (about 91 colluding accounts) | 1 095 | 0.012-0.019 | ≤ 4 052 | 0.010-0.013 (`LightGBMPoisson`: all 12 worlds to ±2 % or ±1 %); about 0.048 (`PoissonGLM`: all 12 worlds to ±2 %) |

Bits are counted against a ±3 sd prior of the model's own block ratios; a world's 90 totals to ±2 % cost 197 bits (`LightGBMPoisson`) or
285 bits (`PoissonGLM`).

**Stated residual** (on the rules page, D-167): choosing among many
submissions gains about 0.01 to 0.02 on a hidden cell mean, so
differences of that size on the table are not evidence. Probing reaches
that scale for a strong model, and about 0.05 for a weak one, only when
every scored slot of a year is spent on deliberately degraded submissions
(each probe floors a world of the probed cell, visible as
$n_\text{floored} \ge 1$ in a public record next to public prediction
files); it is out of bounds in every track (§14.8.8) and a reason for
withdrawal; the rules page states this line too. The constants of this
section come from one synthetic model (probe A) and one fitted world
(probe B) and are *(prov.)*; they are
re-measured with the fitted baselines on the open worlds of the suite
before the rules page is final. No package of the stage owns that
re-measurement yet: to be fixed by the package BASE or DOCS, recorded as
D-187+; until it is done the rules page prints these numbers as
provisional.

#### 14.8.8 Licence, publicity, conduct

- **Licence** (owner-approved, O7). By opening the pull request the
  submitter releases the prediction files and the metadata of
  `submission.json` under CC0-1.0, the licence of the generated data
  (`DATA_LICENSE`), and states the right to do so; `licence` must be
  `"CC0-1.0"` (E210) and is set by the submitter (`--licence`, no default).
  Code behind `code_url` keeps its own licence.
- **Everything is public and permanent**: the pull request with the
  prediction files (`refs/pull/<N>/head`), the metadata, the GitHub login,
  the commit author of the pull request's commits, the result record, the
  event log, the bot's comments. Nothing is private; no e-mail address is
  collected by the leaderboard. An amendment `redact` (§14.9.5) hides
  fields on the site; removal from git history is an owner action.
- **Out of bounds in every track**: recovering seeds, keys or generator
  state; exploiting identifiers or file artefacts; probing the scorer with
  submissions made to learn about the hidden truth; automated or
  coordinated submissions; more than one account per team. Weaknesses
  are reported privately (`SECURITY.md`, private vulnerability reporting),
  not exploited.
- **Disputes**: a public issue with the label `leaderboard-dispute`;
  maintainers answer in the issue; the outcome is an amendment, which the site
  shows (of a withdrawal the pull request, the date and one of the fixed
  reasons of §14.9.5); the owner decides appeals. Grounds for withdrawal: false
  declarations, more than one account, out-of-bounds behaviour. A rescore after
  a defect applies to every entry that is not withdrawn (mode `rescore`,
  §14.9.2).
- **Mode of operation** (owner-approved, O7): scoring is unattended (the
  environment `suite-2027-1` has no required reviewer); the leaderboard of
  `suite-2027.1` stays switched off (`LEADERBOARD_ENABLED` unset) until the
  owner switches it on (runbook step 25). The owner's practice round on
  `suite-practice` (runbook step 13, before rc1, for X10) sets the same
  switch with `LEADERBOARD_SUITE` and `LEADERBOARD_ENV` naming the practice
  suite, and step 25 switches it off before changing the suite (D-202).
- Disclaimer on the page: synthetic data; a rank says nothing about real
  tariffs.

### 14.9 Scoring pipeline, ledger and site

Decisions: D-168 (pipeline), D-169 (ledger, events, site), D-163 (the scoring
environment), D-165 (key purposes), D-186 (owner-approved: key custody and home
of the leaderboard, O4), D-185 (owner-approved: CI during the stage, O3), D-167
(owner-approved: unattended scoring, O7), D-183 (PyYAML, workflow tests), D-219
to D-222 (what the code of `leaderboard/` adds), D-223 (queue and agreement of
files), D-224 (workflows and lock files), D-225 (baseline runner). Packages: LB
(`leaderboard/*.py`, its rules, amendments and submissions,
`tests/leaderboard/**`), BASE (`leaderboard/baselines/**`,
`tests/test_baseline_runner.py`), WF (the four suite and leaderboard workflows,
`.github/actions/scoring-env/action.yml`, `leaderboard/env/*.txt`,
`tests/test_workflows.py`), REL (`ci.yml`, `nightly.yml`, `release.yml`), DOCS
(`pages.yml`).

**Home and custody** (D-186, owner-approved). The leaderboard lives in
this repository. The master key $K$ of `suite-2027.1` is an environment
secret `INSBENCH_SUITE_KEY` of GitHub Actions (environments
`suite-2027-1` and `suite-2027-1-build`) plus one offline copy held by the
owner; scoring runs unattended in Actions; the ledger is the branch
`leaderboard-data`; the site is GitHub Pages. No key exists until the
owner creates one (runbook step 17); no package creates, sees or
stores a real key; the only key in the repository is the public practice
key `000102…1f` in `leaderboard/practice.key` (64 hex characters, no
newline). Every step of the pipeline is a `python -m leaderboard.<module>`
call behind the `Forge` protocol (§14.9.8), so the same code runs offline
with `--key-file` and `LocalForge` (the offline custody that D-186 keeps
available needs no code change). Nothing a participant sends is ever executed.

#### 14.9.1 Workflows, environments, variables

Every workflow file: top-level `permissions:` declared; every `uses:` pinned to
a 40-hex commit SHA (the tag in a trailing comment); fixed runner labels
(`ubuntu-24.04` in the four suite and leaderboard workflows); `timeout-minutes`
on every job; no `pull_request_target`; no `${{ github.event.* }}`, `${{
github.head_ref }}` or other event text inside a `run:` block (values travel
through `env:` or `GITHUB_EVENT_PATH`); artifact names end in `-${{
github.run_attempt }}` (one exception: `dist` of `release.yml`, §14.13.4). The
four suite and leaderboard workflows set `defaults: {run: {shell: bash}}`,
which stops at a failure inside a pipe as well. A workflow that names a key
environment uses no cache (`enable-cache: false`, no `actions/cache`, no
`cache:` input), never checks out a pull-request ref, and installs Python
packages only through the composite action of §14.9.7 (D-183; asserted by
`tests/test_workflows.py`).

| File | `name:` | Triggers | Permissions | Environment | Secrets | Guard |
| --- | --- | --- | --- | --- | --- | --- |
| `ci.yml` (REL) | `CI` | `push` to `main`; `pull_request` with `paths-ignore: ["leaderboard/submissions/**"]`; `workflow_dispatch`; weekly `schedule` (§14.13.2) | `contents: read` | none | none | job `test-os` on pull requests only while public: `if: ${{ !github.event.repository.private \|\| github.event_name != 'pull_request' }}` (the reduced private matrix, D-185); jobs §14.13.2 |
| `nightly.yml` (REL) | `Weekly` | `schedule` `"17 3 * * 1"`; `workflow_dispatch` | `contents: read` | none | none | jobs §14.13.3 |
| `release.yml` (REL) | `Release` | `push` of tags `v[0-9]+.[0-9]+.[0-9]+` (no rc tags); `workflow_dispatch` with the boolean input `dry_run` (default `true`: build and check, publish nothing) | top `contents: read`; job `publish` `id-token: write`; job `draft-release` `contents: write` | `pypi` (job `publish`, owner as reviewer, tags `v*`) | none (trusted publishing) | `publish`: `github.event_name == 'push' && github.ref_type == 'tag'`; jobs §14.13.4 |
| `pages.yml` (DOCS) | `Site` | `push` to `main` with `paths: ["docs/**", "mkdocs.yml", "insbench/**", "leaderboard/amendments/**", "leaderboard/rules/**"]` (the API reference is built from the docstrings, and the rules file carries the marks); `workflow_run` of `["Leaderboard scoring"]`, `types: [completed]`; `workflow_dispatch`; a commented fallback `schedule` (§14.9.9) | top `{}`; `build` `contents: read`, `pages: read`; `deploy` `pages: write`, `id-token: write` | `github-pages` (job `deploy`) | none | `deploy`: `github.ref == 'refs/heads/main' && !github.event.repository.private` and the ledger-head skip of §14.9.9 |
| `suite-open.yml` (WF) | `Suite (open)` | `pull_request` with `paths: ["insbench/**", "pyproject.toml", ".github/workflows/suite-open.yml"]`; `push` to `main`; `schedule` `"41 2 * * 1"`; `workflow_dispatch` | `contents: read` | none | none (the public practice key is read from `leaderboard/practice.key`) | jobs §14.9.10 |
| `suite-hidden.yml` (WF) | `Suite (hidden)` | `workflow_dispatch` with inputs `mode` (`build`, `verify`) and `suite` (`suite-2027.1`, `suite-practice`); `schedule` `"23 4 1 * *"` (verify of `suite-2027.1`; exit 0 with the line `manifest not complete` while its manifest is `open-only`). No input `sample_streams` (O5) | top `{}`; `wheel` `contents: read`; `generate` `contents: read`; `draft-release` `contents: write` | `generate`: `${{ inputs.suite == 'suite-practice' && 'suite-practice' \|\| (inputs.mode == 'build' && 'suite-2027-1-build' \|\| 'suite-2027-1') }}` | `INSBENCH_SUITE_KEY` in exactly one step of `generate` | every job: `github.ref == 'refs/heads/main'`; jobs §14.9.10 |
| `submission-check.yml` (WF) | `Submission check` | `pull_request` with `types: [opened, synchronize, reopened, ready_for_review]` and `paths: ["leaderboard/submissions/**"]` | `contents: read` | none | none | job `check`: `vars.LEADERBOARD_ENABLED == 'true' \|\| github.event.pull_request.head.repo.fork` |
| `leaderboard-score.yml` (WF) | `Leaderboard scoring` | `workflow_run` of `["Submission check"]`, `types: [completed]`; `schedule` `"41 5 * * *"`; `workflow_dispatch` with inputs `mode` (`sweep`, `reference`, `rescore`; default `sweep`), `pr` (string, default `""`) and `skip` (string, default `""`: submission ids, separated by spaces, that mode `rescore` leaves as they are) | top `{}`; per job §14.9.2 | job `score`: exactly `${{ vars.LEADERBOARD_ENV }}` | `INSBENCH_SUITE_KEY` in exactly one step (`Truth tables`) of job `score` | every job but `record`: `github.ref == 'refs/heads/main' && (vars.LEADERBOARD_ENABLED == 'true' \|\| (github.event_name == 'workflow_dispatch' && inputs.mode != 'sweep'))` |

- The guard of `leaderboard-score.yml` lets a maintainer's dispatch in mode
  `reference` or `rescore` run while the switch is off, so the reference rows
  are scored and read before the owner opens the table (runbook step 25);
  event-driven and scheduled sweeps do nothing until `LEADERBOARD_ENABLED` is
  `true`. A skipped job never starts a runner. The job `record` asks for `main`
  and a successful `validate` only, not for the switch: if the leaderboard is
  switched off while a run is going on, the reserved pull requests would
  otherwise stay closed without an outcome (D-224).
- `submission-check.yml` is feedback for the participant, not a control: its
  workflow file and its code are the pull request's own (the merge commit). Job
  `check` (`ubuntu-24.04`, 20 minutes): `actions/checkout`
  (`persist-credentials: false`, `fetch-depth: 2`), the step "Suite and lock
  file" (outputs `suite` and `python`), `astral-sh/setup-uv`
  (`enable-cache: false`, `activate-environment: true`, Python of the lock
  header), `uv pip install --require-hashes -r
  "leaderboard/env/$LB_SUITE.txt"`, then `python -m leaderboard.sweep check-pr
  --summary "$GITHUB_STEP_SUMMARY"`, both with `LB_SUITE` from the output
  `suite`; the checked-out `insbench/` is imported from the
  working directory. `check-pr` finds the added directory from `git diff
  --name-status --no-renames HEAD^1 HEAD` (E401-E403), runs `read_submission`
  and the open-task Scores (§14.8.2), writes the table or the problems to the
  step summary and exits 1 when invalid. Its concurrency group is
  `submission-check-${{ github.event.pull_request.number }}` with
  `cancel-in-progress: true`. The job does not depend on repository variables,
  because they are reported to be empty in a `pull_request` run of a fork
  (GitHub's documentation is silent; D-224), and a skipped check would leave
  every participant from outside at E504. It therefore runs for a fork whatever
  the switch says, and the suite is `vars.LEADERBOARD_SUITE` or, if that is
  empty, the key `suite` of the added `submission.json` when a lock file of
  that name exists, else `suite-2027.1`. The scoring run, which has the
  variables, compares the suite again (E207).
- In each of the two workflows that name `INSBENCH_SUITE_KEY`, the secret
  appears in exactly one step of one job (`suite-hidden.yml`: one step
  "Hidden suite" that runs `build` or `verify --regenerate` by the mode
  passed through `env:`; `leaderboard-score.yml`: "Truth tables").

**Environments** (D-164, D-186; created by the owner, runbook step 12; each
with deployment branches "Selected branches and tags" → `main`, so a workflow
on another branch cannot read the secret). They have to exist before the
workflow files that name them reach `main`: GitHub creates a missing
environment on first use, without a reviewer and without a branch rule.

| Environment | Used by | Required reviewers | Secret |
| --- | --- | --- | --- |
| `suite-2027-1` | `leaderboard-score.yml` job `score`; `suite-hidden.yml` mode `verify` | none (unattended scoring, O7) | `INSBENCH_SUITE_KEY` = $K$ of `suite-2027.1` |
| `suite-2027-1-build` | `suite-hidden.yml` mode `build` of `suite-2027.1` | the owner ("Prevent self-review" off) | `INSBENCH_SUITE_KEY` = the same $K$ |
| `suite-practice` | both workflows on `suite-practice` | none | `INSBENCH_SUITE_KEY` = the practice key |
| `pypi` | `release.yml` job `publish` (deployment tags `v*`) | the owner | none |
| `github-pages` | `pages.yml` job `deploy` | none | none |

**Repository variables** (runbook steps 13 and 25):

| Variable | Values | Read by |
| --- | --- | --- |
| `LEADERBOARD_SUITE` | `suite-practice` or `suite-2027.1` | both leaderboard workflows (rules file, lock file, suite of every check and record), `pages.yml` (`build_site --suite`; `suite-2027.1` when unset) |
| `LEADERBOARD_ENV` | `suite-practice` or `suite-2027-1` | `jobs.score.environment` of `leaderboard-score.yml`; `plan`, through `LB_ENV` (the pair check below) |
| `LEADERBOARD_ENABLED` | `true` switches the leaderboard on; unset or any other value switches it off | the guards above |

`plan` exits with status 1 and the line `LEADERBOARD_SUITE and
LEADERBOARD_ENV do not match` unless the pair is (`suite-practice`,
`suite-practice`) or (`suite-2027.1`, `suite-2027-1`). Labels:
`leaderboard:reference`, `leaderboard:allow-new-account` (pull requests),
`leaderboard-dispute` (issues).

#### 14.9.2 `leaderboard-score.yml`: the job graph

```text
wheel ──▶ validate ──▶ reserve ──▶ score ──▶ record
(no secret)  (no secret,   (write token,  (environment   (write token,
 builds the   read token)   no secret)     vars.LEADERBOARD_ENV;  no secret;
 wheel)                                    key in one step)       always())
```

| Job | Needs | Runs if | Token permissions | Secret | May | May not |
| --- | --- | --- | --- | --- | --- | --- |
| `wheel` | — | the guard | `contents: read` | none | check out `main`; `uv build --wheel` with the build back end pinned by hash (§14.9.7); output `sha256`; upload artifact `insbench-wheel-<attempt>` (3 days) | hold the key; read pull-request content |
| `validate` | `wheel` | the guard | `contents: read`, `pull-requests: read`, `actions: read` | none | read pull requests through the API; fetch their head commits into a bare repository; parse `submission.json` and `.npy` bytes; compute open-task Scores from public seeds; upload artifact `queue-<attempt>` (3 days) | write anything to GitHub; hold the key |
| `reserve` | `validate` | the guard and `needs.validate.outputs.n_valid != '0'` | `contents: write`, `pull-requests: write` | none | close and reopen pull requests; push one commit of `reserved` events to `leaderboard-data`; upload artifact `reserved-<attempt>` (7 days) | read submission bytes; comment |
| `score` | `wheel`, `validate`, `reserve` | the guard and `needs.reserve.outputs.n_reserved != '' && needs.reserve.outputs.n_reserved != '0'` | `contents: read` | `INSBENCH_SUITE_KEY`, step `Truth tables` only | regenerate hidden tasks; score; build and MAC the records; upload artifact `results-<attempt>` (7 days), whose id is the output `results` | write to GitHub; print anything but the fixed lines below; upload a truth table |
| `record` | `validate`, `reserve`, `score` | `always() && github.ref == 'refs/heads/main' && needs.validate.result == 'success' && needs.validate.outputs.n_decided != '0'` (without the switch, §14.9.1) | `contents: write`, `pull-requests: write` | none | push one commit of events and results to `leaderboard-data`; comment; close and reopen pull requests | read submission bytes; compute a Score |

Workflow-level settings: `permissions: {}`; `defaults: {run: {shell: bash}}`;
`concurrency: {group: leaderboard-score, cancel-in-progress: false}` (one run
at a time; GitHub keeps one waiting run per group: a waiting sweep that a newer
run replaces loses nothing, because the sweep is idempotent, but a waiting run
of mode `reference` or `rescore` has to be started again); `env: {LB_SUITE:
"${{ vars.LEADERBOARD_SUITE }}", LB_ENV: "${{ vars.LEADERBOARD_ENV }}",
LB_MODE: "${{ inputs.mode || 'sweep' }}", LB_PR: "${{ inputs.pr }}", LB_SKIP:
"${{ inputs.mode == 'rescore' && inputs.skip || '' }}"}` (`LB_ENV` is read by
`plan` only; `LB_PR` with mode `sweep`, and `LB_SKIP` with a mode other than
`rescore`, are refused with exit 1). After a failure all jobs of a run are
started again, never only the failed ones, because the artifacts carry the
number of the attempt. Timeouts: `wheel` 10, `validate` 20, `reserve` 10,
`score` 30 *(prov.)*, `record` 10 minutes. Every job runs on `ubuntu-24.04`.

**Checkouts.** Every checkout but that of the ledger is of `github.sha`, so
that all jobs of a run use one commit of `main`. Every checkout has
`persist-credentials: false`, except the one of `leaderboard-data` in `reserve`
and `record`, which keeps the job token for the push. Jobs that import insbench
(`validate`, `score`) check out `main` at the workspace root with
`sparse-checkout: "leaderboard\n.github/actions"` (cone mode), so that no
`insbench/` directory of `main` shadows the installed wheel, and `main` again
at `suite-data/` with `sparse-checkout: insbench/suite/data` (the committed
definition and manifest, passed as `--suite-data
suite-data/insbench/suite/data`). `reserve` and `record` check out `main` with
`sparse-checkout: leaderboard`. Every checkout of `leaderboard-data` (path
`ledger`) has `continue-on-error: true`: before the first push the branch does
not exist and the ledger is empty. A failed checkout would look the same and
open every quota; therefore `plan`, `reserve` and `record` compare the checkout
with the head of the branch (`Forge.branch_head`) and exit 1 if they differ.

**Standard library only.** `leaderboard.sweep plan`, `leaderboard.sweep
reserve`, `leaderboard.record`, `leaderboard.ledger`,
`leaderboard.quotas`, `leaderboard.comments`, `leaderboard.forge` and
`leaderboard.build_site` import nothing outside the standard library and
`leaderboard` (a test imports them under a meta-path hook that refuses
`numpy`, `pandas`, `scipy` and `insbench`); they run under the runner's
`python3` before or without any install. `validate`, `truth`, `score` and
`check-pr` import insbench.

**Job `validate`.** Steps: the three checkouts; `plan` (`python3 -m
leaderboard.sweep plan --ledger ledger --out "$RUNNER_TEMP/queue"`, env
`GH_TOKEN: ${{ github.token }}`); if `steps.plan.outputs.n_candidates !=
'0'`: the composite action (§14.9.7) and `validate` (`python -m
leaderboard.sweep validate --queue "$RUNNER_TEMP/queue" --ledger ledger
--suite-data suite-data/insbench/suite/data`); upload `queue-<attempt>`.
Job outputs: `n_valid: ${{ steps.validate.outputs.n_valid || '0' }}` and
`n_decided: ${{ steps.validate.outputs.n_decided ||
steps.plan.outputs.n_decided }}` (so that rejections found by `validate`
are recorded).

`plan`, for the suite `LB_SUITE` and the mode `LB_MODE`:

1. Checks the variable pair (§14.9.1; with `--forge` only if `LB_ENV` is
   set), that the rules file `leaderboard/rules/$LB_SUITE.json` (§14.8.5)
   parses and names a known rules version, and that the committed manifest of
   the suite (under `--suite-data`, read with `json`) is `complete`; it gives
   the limit of E103. Otherwise exit 1.
2. Pages through `GET /repos/{owner}/{repo}/pulls?state=open&sort=created&direction=asc&per_page=100`
   (every page; base `main`), skips drafts. In mode `sweep` it skips pull
   requests with the label `leaderboard:reference`; in mode `reference` it
   keeps only those with the label and an `author_association` of
   `OWNER`, `MEMBER` or `COLLABORATOR` (and only `pr` if given); in mode
   `rescore` it reads no pull request list (step 9).
3. Stale rule: a pull request whose last event in the suite
   (§14.9.3) is `rejected`, or `deferred` with code E504, for its current
   head, with `at` more than `stale_days` × 86 400 s ago, is handed to
   `record` for closing with the stale comment (§14.9.6).
4. Drops every pull request whose current head already has a terminal
   event (`rejected` or `scored`) in the suite, before any further call, and
   every one whose current head has a `reserved` event without an outcome: it
   is never decided a second time. A line on stderr names each such
   reservation and says that a maintainer completes it with mode `rescore`
   and its number.
5. For each remaining pull request, in the order of the queue (below): in mode
   `sweep` first E503 (§14.8.5), before any file is listed; the rejections of
   this run count, and there is no event when the author has no check run for
   the head commit. The rest happens inside a block that maps any exception to
   E499 (rejected; exceptions below): `changed_files`, at most one file more
   than the limit of E103; if no path starts with `leaderboard/submissions/`
   (the `README.md` there does not count) it is not a submission and is ignored
   without an event, with a line in the log if the list was cut. Then the pull
   request is read again: it must be open at the same head, otherwise it is
   left to the next sweep. Then E103 (the message has GitHub's own count of
   changed files), E401, E402, E403, E105 on the directory name, E404 against
   the results (withdrawn ones too) and pending reservations of the suite.
6. E504 (check): there must be a run of `submission-check.yml` with `event`
   `pull_request` and `head_sha` equal to the head, `status` `completed`,
   `conclusion` `success` or `failure`, `head_repository` equal to the pull
   request's head repository, `actor` equal to its author, and at least one job
   with `started_at` set and a runner name (an expired approval run has none).
   The conclusion itself is not trusted. The jobs of at most 5 completed runs
   are looked up, the newest first. A pull request whose head repository is
   unknown (deleted fork) or whose author is unknown (GitHub's account `ghost`)
   gets E499. E504 (age): §14.8.5. Both reasons are examined; what holds goes
   into one comment, and the event has the code once.
7. Quotas: E501 and E502 counted from the ledger (§14.8.5); these defer. A pull
   request that E504 defers is not asked about them.
8. The first `max_candidates_per_sweep` (20) pull requests that pass are the
   candidates; the rest wait without an event. Mode `reference` skips E503 and
   steps 6 and 7; mode `rescore` skips steps 2 to 8.
9. Mode `rescore`: the candidates are the results of the suite (or those of
   pull request `pr`), at their recorded `head_sha`, fetched from
   `refs/pull/<N>/head` of the base repository. Left out, with a line in the
   log, are the results that an amendment withdraws (§14.9.5) and those named
   in `LB_SKIP`; an id in `LB_SKIP` without a result, or nothing left to score,
   is exit 1. If `pr` has a reservation without an outcome, only that is
   completed. `plan` and `validate` read the amendments of the checkout
   (`--amendments`, default `leaderboard/amendments`); a missing directory or
   an invalid amendment is exit 1.
10. Writes `queue/plan.json` (candidates with number, head, author,
    `submission_id` and `place`; `null` in mode `rescore`) and
    `queue/decisions.json` (one decision per pull request handled: `rejected`
    with problems, `deferred` with a code, `stale`), and the outputs
    `n_candidates` and `n_decided`.

**Order of the queue** (D-223). In mode `sweep` the *place* of a pull request is
the time (`created_at`) of the first run of `submission-check.yml` that its
author made for its present head commit from its head repository. A new commit
therefore gets a new place. The opening of the pull request does not count,
because it may be older than the files, nor does the date of the commit, which
its author writes. There are three groups, one after the other:

- heads with a completed run (`status` `completed`, `conclusion` `success` or
  `failure`) that have no `void` event;
- heads with a completed run that were reserved before and ended `void`;
- heads without a completed run, which cannot be scored yet (E504).

Inside a group the accounts take turns: the first pull request of every account
by place, then the second of every account, and so on. A pull request whose
runs could not be read waits without an event, with a line in the log. In mode
`reference` the order is that of opening, in mode `rescore` that of the
results.

**What rejects nobody** (D-220). E499 is terminal for a head commit, so it
is only for faults of one pull request:

- When GitHub does not answer (`ForgeUnavailableError`, §14.9.8), `plan`,
  `validate` and `reserve` stop there, and the pull requests that are left
  wait for the next run without an event. `plan` stops in the same way when
  fewer than 300 requests *(prov.)* of the hourly limit are left: the later
  jobs need them.
- `validate` exits 1 and rejects nobody when the runner fails (disk, memory),
  when an open task cannot be rebuilt or when a result file of the ledger is
  damaged.

`validate`, per candidate, inside a block that maps any other exception to
E499: in a fresh bare repository under `$RUNNER_TEMP`, `git -c
protocol.version=2 -c fetch.fsckObjects=true fetch --depth=1 --no-tags
--filter=blob:limit=200k <base repository URL> <head sha>` (a blob of 204,800
bytes or more is never transferred; a commit that fails fsck, or a fetch that
writes more than 128 MiB *(prov.)*, is E499); `git ls-tree -z <sha>
leaderboard/submissions/<id>/` (at most 1 MiB; names decoded with
`errors="surrogateescape"`; E102 to E104 on the listing alone);
`GIT_NO_LAZY_FETCH=1 git cat-file -s` for each size (a missing blob is an
oversized file: E302, or E201 for `submission.json`); `git cat-file blob` into
memory. Nothing is checked out, so no hook, filter, submodule or symlink is
materialised, and no byte is executed, imported or used as a path. Then
`read_submission(mapping, manifest, allow_reference=<the candidate is a
reference row>, directory_name=<submission_id>)`, E405 (`files_sha256` equal to
a result of the suite that no amendment withdraws; not asked in mode
`rescore`), the open-task Scores (`score_submission(..., part="open")` with
truth tables of the open tasks from their public seeds), the sketch and
`derived_auto` (§14.9.6). For a valid candidate it writes the canonical files
to `queue/<slot>/<k>.npy` under names chosen by the bot ($k$ = 0, 1, … in
sorted file-name order; the slot is `<pr>`, in mode `rescore`
`<pr>-<submission_id>`, because one pull request can have several results) and
adds a `valid` decision with the metadata as validated, the name → index →
SHA-256 table, the open scores, the sketches, `derived_auto` and `after` (empty
in mode `rescore`): the pull requests of the valid candidates of this run with
an earlier place in the queue (not only an earlier turn) that have the same
submission id, identical files, or files that agree (§14.9.6) with those of
another account's. Such a candidate waits for them (job `reserve`), because a
copy is recognised against results only. Files are never compared with those of
a withdrawn entry, so a submitter whose files were copied can hand them in
again once the copy is withdrawn; the id of a withdrawn entry stays taken.
Outputs `n_valid`, `n_decided`; neither counts a candidate with `after`.

**Job `reserve`** (`python3 -m leaderboard.sweep reserve --queue
"$RUNNER_TEMP/queue" --ledger ledger --out "$RUNNER_TEMP/reserved"`, env
`GH_TOKEN`). For each `valid` decision in queue order, after the pull requests
in its `after`, wherever these stand in the queue: if one of them was reserved
in this run, or itself waits for one that was, it is left to the next run (no
event); if none was, it is taken now, so nobody waits unless something was
reserved. In mode `sweep` E501 and E502 are counted again from the ledger plus
the reservations of this run; if a quota is reached the decision becomes
`deferred`. Otherwise (mode `sweep` and `reference`): close the pull request,
read it again, and require it to be closed with the validated head; if the head
moved, reopen the pull request and drop the decision (no event: the new head is
decided by a later sweep); else write a `reserved` event. The state that is
read after the close counts, not the answer to it, and a close that failed is
tried a second time. Then one commit `leaderboard: reserve
<run_id>/<run_attempt>` is pushed (§14.9.3). If the push fails after three
attempts, every pull request closed by this job is reopened and the job exits 1
(nothing is scored; `record` records the other decisions). Mode `rescore`
writes no event and closes nothing. Output `n_reserved`; artifact
`reserved-<attempt>` (uploaded with `if: always()`) with `reserved.json`: the
lists `reserved`, `decisions` (what became of the other `valid` ones) and
`released` (pull requests that this job closed, did not reserve and could not
open again; `record` opens them). Closing before scoring freezes the head, so
`refs/pull/<N>/head` keeps exactly the bytes that are scored, and the quota is
debited before any Score exists.

**Job `score`.** Steps: the three checkouts; the composite action; the
downloads of `queue-<attempt>` and `reserved-<attempt>`; then

```yaml
      - name: Truth tables                     # the only step that sees the key
        env: {INSBENCH_SUITE_KEY: "${{ secrets.INSBENCH_SUITE_KEY }}"}
        run: python -W error -m leaderboard.sweep truth --reserved "$RUNNER_TEMP/reserved" --suite-data suite-data/insbench/suite/data --out "$RUNNER_TEMP/truth" --key-env INSBENCH_SUITE_KEY
      - name: Score                            # no key in this step's environment
        run: python -W error -m leaderboard.sweep score --queue "$RUNNER_TEMP/queue" --reserved "$RUNNER_TEMP/reserved" --truth "$RUNNER_TEMP/truth" --ledger ledger --suite-data suite-data/insbench/suite/data --out "$RUNNER_TEMP/results"
      - name: Delete the truth tables
        if: always()
        run: rm -rf "$RUNNER_TEMP/truth"
      - uses: actions/upload-artifact@<40-hex>
        id: results  # its artifact-id is the output `results` of the job
        if: always()
        with: {name: "results-${{ github.run_attempt }}", path: "${{ runner.temp }}/results", retention-days: 7, if-no-files-found: ignore}
```

- `truth` reads only `reserved.json` (the list of reserved submissions and
  the suite cells they need), the committed definition and manifest, and
  the key. It reads no byte of a submission and no ledger record.
  For every hidden task of the needed cells it builds the task from $K$
  (§14.5), applies the truth gate of D-162 (§14.6: a mismatch raises
  `SuiteMismatch`), and writes `scoring_table(...)` with `write_truth` to
  `$RUNNER_TEMP/truth/<task>.truth.npz` (mode 0600, C2), and
  $K_\text{mac}$ (§14.9.3) as 32 raw bytes to
  `$RUNNER_TEMP/truth/ledger-mac.key` (mode 0600). It prints exactly one
  line, `truth step done` or `truth step failed`; any exception, warning
  or `SuiteMismatch` gives `truth step failed` and exit status 1; no
  traceback is printed. In `truth` and `score` standard output and standard
  error go to the null device, except for the fixed lines, and every warning
  is an error. `truth` removes the key from the environment after it has read
  it, and after a failure it deletes the directory of the truth tables.
- `score` holds truth tables, attacker-chosen floats and the derived
  $K_\text{mac}$, but not the master key $K$ nor any task key. It first runs
  `verify_ledger` on the results of the suite with $K_\text{mac}$ (§14.9.3); a
  mismatch prints `ledger verification failed` and exits 1 (every reservation
  of the run is then voided by `record`). For each reservation it re-checks
  every canonical file (size, the 128 header bytes, finiteness, range, SHA-256
  against `decisions.json`), reads the truth tables with `read_truth`, calls
  `score_submission(..., part="hidden", rules=RULES[<rules file>])`, builds the
  result record (§14.9.4), adds the MAC and writes `results/<slot>.json`. Any
  exception for a submission makes it E900 for that submission. A submission is
  also E900 unless the ledger checkout, whose MACs were verified, holds its
  reservation of this run and attempt, or in mode `rescore` the result that it
  replaces or the open reservation that it completes, with a `derived_auto`
  that names nothing that the verified record lacks. It prints one line per
  reservation, `<pr> scored` or `<pr> E900`, or the one line `score step
  failed` when `reserved.json` or the variables cannot be read, and nothing
  else. Exit 0 only if every reservation was scored.
- If `truth` fails, `score` does not run and `results` is empty: every
  reservation of the run becomes `void` (E900). This is the case when the
  environment no longer reproduces the suite (numpy drift, a changed
  generator): no number is published from a truth that does not match the
  published data.

**Job `record`** (`python3 -m leaderboard.record --queue … --reserved …
--results … --ledger ledger`; env `GH_TOKEN`; the download of
`reserved-<attempt>` has `continue-on-error: true`, that of `results-<attempt>`
`continue-on-error: ${{ needs.score.result != 'success' &&
needs.score.outputs.results == '' }}`: it may fail only if job `score` did not
succeed and uploaded nothing. If results exist and do not arrive, job `record`
fails and records nothing, and the reservations stay open instead of becoming
`void`). For each decision:

| Decision | Ledger files | Pull request | Comment |
| --- | --- | --- | --- |
| reserved, result present | `leaderboard/results/<suite>/<id>.json` (or `.r<K>.json`) and a `scored` event | stays closed | the result (§14.9.6) |
| reserved, no result | a `void` event, code E900 | reopened | E900, once per head commit |
| rejected (E1xx-E4xx, E499) | a `rejected` event with the codes | stays open | the problems, once |
| deferred (E501-E504) | a `deferred` event, unless the last event of this pull request and head is a deferral with the same codes | stays open | the message, once per head commit and code |
| stale | none | closed | the stale text |
| released (closed by `reserve`, not reserved) | none | reopened | none |

The reservations are those of this run and attempt in the ledger, not the
answer of `reserve`: a push whose answer was lost is thus found. A result
counts only if it agrees with its decision in suite, kind, revision,
submission id, account, pull request, head commit, `files_sha256`, run and
attempt, and if its path in the ledger is free; otherwise the reservation is
void. If `reserved.json` is missing (`reserve` broke off), a valid submission
without a reservation whose pull request is closed at the validated head is
reopened. A released pull request is reopened whatever its head is. Recording
a run twice changes nothing.

All files go into one commit `leaderboard: record <run_id>/<run_attempt>`
(§14.9.3), pushed before any comment, close or reopen; then each pull request
is handled inside its own block, those that this run closed first (scored,
void, unfinished, released), then the others, and a failed API call is logged
in the job summary and not retried (the ledger is authoritative). A reservation
that has neither a `scored` nor a `void` event (the push of `record` failed)
keeps counting and is completed by a maintainer with mode `rescore` and input
`pr`. The job writes a summary table of the decisions (public values only) to
`$GITHUB_STEP_SUMMARY`.

**Mode `rescore`** (a scorer or suite defect, or a new rules version, §14.8.6):
`validate` refetches each result's recorded head from `refs/pull/<N>/head` and
requires its `files_sha256` to equal the record's; `reserve` closes nothing and
writes no event; `score` scores under the rules version of the rules file;
`record` writes `<id>.r<K+1>.json` with `"supersedes": K` and a `scored` event
of mode `rescore`. Nothing counts against a quota. It is all or nothing: if the
files of one result cannot be read any more, `validate` exits 1 and names the
entry, and the maintainer decides whether to start the run again with its id in
the input `skip`. The entry then keeps its old result, which the table shows
with its rules version (§14.8.6).

#### 14.9.3 Events, states and the ledger

The ledger is the orphan branch `leaderboard-data`, append-only. The
first job of `leaderboard-score.yml` that pushes (`reserve` or `record`)
creates it with the job token when the checkout found no branch. Layout:

```text
leaderboard/results/<suite>/<submission_id>.json          revision 1
leaderboard/results/<suite>/<submission_id>.r<K>.json     revision K >= 2
leaderboard/events/<YYYY-MM>/<pr>-<head_sha[:12]>-<run_id>-<outcome>.json
```

(`YYYY-MM` of `at`; the run id and outcome in the name keep every file
new, so `reserved` and its `scored` or `void` are two files. GitHub keeps the
run id when a run is started again: from attempt 2 on,
`<run_id>.<run_attempt>` takes the place of `<run_id>`.) Every file
is canonical JSON (`json.dumps(obj, sort_keys=True, separators=(",",
":"), ensure_ascii=True, allow_nan=False)`) plus a newline. A job pushes
one commit (author `github-actions[bot]`), with up to three attempts
(fetch, re-apply the new files, push); it refuses to create a commit that
modifies, renames or deletes any existing path. The branch ruleset
(runbook step 9: restrict deletions, block force pushes) is the second
guard. `ledger.append` makes the commit in the object database, so that no
index, filter or hook of the checkout takes part; it checks every new file
against its schema and path, and it refuses a directory that is not the clean
top level of its own repository on the ledger branch. After the last attempt
it reads the branch once more: a push that arrived although its answer was
lost is a success.

Readers accept only the canonical form of a file and the exact set of keys;
the files of `main` (rules, amendments) may have CRLF line ends, because git
on Windows may check them out so.

**Event file**, schema 1:

```json
{"schema": 1, "suite": "suite-2027.1", "mode": "sweep", "pull_request": 17,
 "login": "alice", "user_id": 1234567, "head_sha": "<40 hex>",
 "outcome": "reserved", "codes": [], "submission_id": "ridge-glm-v2", "result": null,
 "run_id": 51234567890, "run_attempt": 1, "at": "2027-02-01T05:41:02Z"}
```

`mode` is `sweep`, `reference` or `rescore`; `outcome` one of the five below;
`codes` the codes in check order (`[]` for `reserved` and `scored`, `["E900"]`
for `void`); `submission_id` `null` when unknown (E105, E402, E499, and E503,
which is decided before the files are listed); `result` the result file stem
(`ridge-glm-v2`, `ridge-glm-v2.r2`) for `scored`, else `null`; `at` UTC to the
second.

**States** of a (pull request, head commit):

| State | Written by | Where | Terminal | Counts for |
| --- | --- | --- | --- | --- |
| `validated` | `validate` | `queue/decisions.json` of the run only | — | nothing |
| `rejected` | `record` (codes from `plan`, `validate`, `reserve`) | event | yes | E503 |
| `deferred` | `record` (codes E501-E504 from `plan` or `reserve`) | event | no | nothing |
| `reserved` | `reserve` | event | no | E501, E502 (mode `sweep`) |
| `scored` | `record` | event and result | yes | (its `reserved` counts) |
| `void` | `record` (E900) | event | no | cancels its `reserved`: the one of the same pull request, head, run and attempt |

Transitions: (none) → `rejected` | `deferred` | `validated`; `validated` →
`reserved` | `deferred` | (none: the head moved, the pull request is reopened);
`reserved` → `scored` | `void`; `deferred` and `void` → a later sweep starts
again from (none), a head commit with a `void` event behind those without one
(§14.9.2). A `reserved` event without an outcome keeps its head commit out of
every later sweep, until a maintainer completes it (§14.9.2). A new push makes
a new head commit and a new attempt; a terminal head is never decided again.

**MAC.** $K_\text{mac} = F(K, \texttt{"insbench.suite.v1"},
\texttt{"ledger-mac"}, \textit{suite})$ with $F$ of D-159 (§14.5; purpose
`ledger-mac` of the closed list of D-165), 32 bytes, computed by
`insbench.suite._keys.ledger_key(key, suite)` (§14.5) in the step `Truth
tables` and nowhere else. For a result record
$r$, `mac` is the lower-case hex of `HMAC-SHA-256(K_mac,
canonical(r without "mac"))` with the canonical JSON above encoded as
ASCII. `verify_ledger(ledger: Path, suite: str, key: bytes) -> None`
(`leaderboard/ledger.py`) checks every file under
`leaderboard/results/<suite>/`: schema, file name against
`submission.submission_id` and `revision`, the revisions of each submission
without a gap (a MAC per file does not show a deleted file; the loss of every
revision of a submission is not detected), and the MAC with
`hmac.compare_digest`; it raises `LedgerError` with one fixed text for every
failure and no value. Records of other suites are not read. Events carry no
MAC: no job that writes them holds $K_\text{mac}$, and forging them needs
write access. At the retirement of a suite the task keys are revealed and
$K$ is not (D-165), so third parties check records by the run and commit
they name; the MAC protects the ledger between sweeps.

#### 14.9.4 The result record

`leaderboard/results/<suite>/<submission_id>[.r<K>].json`, schema 1,
about 0.5 MB with all 360 sketches:

```json
{"schema": 1, "suite": "suite-2027.1", "kind": "submission", "revision": 1, "supersedes": null,
 "submission": {"suite": "suite-2027.1", "submission_id": "ridge-glm-v2",
                "method": "Ridge GLM", "authors": ["A. Author"], "team": null,
                "description": "", "code_url": null, "paper_url": null,
                "track": "blind", "declarations": {"uses_generator_code": false,
                "uses_other_worlds": false, "uses_open_truth": false, "uses_external_data": false,
                "per_task_manual_tuning": false, "derived_from": []},
                "licence": "CC0-1.0", "packed_with": "1.0.0"},
 "submitter": {"login": "alice", "id": 1234567},
 "source": {"pull_request": 17, "head_sha": "<40 hex>", "files_sha256": "<64 hex>", "n_files": 120},
 "scores": {"hidden": {"frequency": {"L0": {"mean": 0.99, "sd": 0.0, "n_worlds": 12, "n_floored": 0}}},
            "open": {"frequency": {"L0": {"mean": 0.9893, "sd": 0.0041, "n_worlds": 8, "n_floored": 0,
                                          "per_world": {"L0-O01": 0.9871}}}}},
 "sketch": {"L0-H01.frequency.npy": {"mean_log": -2.3061, "values": [0.0991]}},
 "derived_auto": [{"submission_id": "gbm-tuned-v3", "files": 12}],
 "scorer": {"rules": "2027.1-r1", "insbench": "1.0.0", "numpy": "2.x.y", "python": "3.12.z",
            "commit": "<40 hex of main>", "lock_sha256": "<64 hex>", "run_id": 51234567890,
            "run_attempt": 1, "scored_at": "2027-02-01T05:44:10Z"},
 "mac": "<64 hex>"}
```

(abridged: `per_world` has 8 entries, `values` 64.)

- `kind`: `submission`, or `reference` in mode `reference`; a rescore keeps
  it. `submission` is `submission.json` without `schema` and `files`; its
  `suite` equals the `suite` of the record. `submitter` is the
  pull request's author. `files_sha256` is that of `Submission`
  (§14.7.5); `n_files` the number of `.npy` files.
- `scores.hidden` and `scores.open`: target → cell label → the published
  fields of §14.8.2 for the cells present, nothing else; `scores.open` is
  `{}` without open files. No per-world hidden value, no seed, no truth,
  no unrounded hidden number, no 128-bit integer ever enters a record.
- `sketch`: §14.9.6. `derived_auto`: the entries of other accounts with files
  that agree with files of this one (§14.9.6), sorted by `submission_id`, each
  once; `files`, from 1 to `source.n_files`, is the number of these files.
  `scorer.commit` is the commit of `main` the run checked out; `lock_sha256`
  the SHA-256 of the lock file; `insbench`, `numpy`, `python` the versions of
  the scoring environment.
- Numbers are JSON numbers of the rounded floats (`repr`); `-0.0` is
  written `0.0`.

#### 14.9.5 Amendments

A ledger file is never edited or deleted. Corrections are new revisions
(mode `rescore`, §14.9.2) or amendment files on `main`, added by a
maintainer's reviewed pull request (CODEOWNERS covers `leaderboard/`):
`leaderboard/amendments/<YYYYMMDD>-<submission_id>.json`, schema 1,
canonical JSON plus a newline:

```json
{"schema": 1, "result": "suite-2027.1/ridge-glm-v2", "action": "withdraw",
 "track": null, "fields": [], "note": "Withdrawn at the request of the submitter.",
 "issue": "https://github.com/<owner>/<repo>/issues/<n>", "by": "<login>", "date": "YYYY-MM-DD"}
```

| `action` | Effect on the site | Other keys |
| --- | --- | --- |
| `withdraw` | the row leaves every table; the list "Withdrawn" has the number of the pull request, the date and `note`, but no submission id and no text of the participant (§14.9.9). No later submission is compared with the entry (E405, §14.9.6) and mode `rescore` leaves it out; its id stays taken (E404) and its quota events keep counting | `track` null, `fields` `[]` |
| `annotate` | `note` is shown as a footnote of the row | `track` null, `fields` `[]` |
| `retrack` | the row is shown in `track` (`"blind"` or `"open"`) with a footnote | `track` set |
| `redact` | the listed fields of `submission` (any of `method`, `authors`, `team`, `description`, `code_url`, `paper_url`) and, with `"login"`, the login are shown as `[redacted]`; git history keeps them, and their removal is an owner action. `note` is not shown | `fields` non-empty |

Every action needs a `note` (1 to 500 characters, one line) and an `issue`, the
URL of an issue on GitHub. For `withdraw` the note is one of five fixed
sentences (`WITHDRAWALS` in `leaderboard/ledger.py`), because a free text or a
submission id could go on saying in public what the withdrawal was to remove
(D-223): `Withdrawn at the request of the submitter.`, `Withdrawn for a false
declaration.`, `Withdrawn because one team used more than one account.`,
`Withdrawn for behaviour that the rules put out of bounds.` and `Withdrawn for
a text that breaks the code of conduct.` The last one rests on
`CODE_OF_CONDUCT.md`; it is not among the grounds of §14.8.8 that the owner
approved and waits for that approval. `date` equals the date of the file name,
so there is at most one amendment per result and day. Several amendments of one
result apply in file-name order. `build_site` refuses (exit 2, naming the file)
an amendment that does not parse, names an unknown result, or has a key set
other than the one above. One exception: with an existing but empty `--results`
directory and no `--ledger-commit` there is no ledger to compare with, and the
amendments are checked for their form only. The job `docs` of `ci.yml` builds
the page in this way beside the amendments of `main`. A missing `--amendments`
directory is always refused, because a mistyped path would bring back withdrawn
and redacted entries. `plan` and `validate` read the amendments too and exit 1
in the same cases, so no scoring run starts while an amendment is invalid.
`leaderboard/amendments/README.md` states these rules.

#### 14.9.6 Copy detection, comments, stale pull requests

**Sketch** (D-168). For a file `<task>.<target>.npy` with values $v$ (float32,
converted to float64) of length $n$: the positions are the first 64 distinct
values, in order of $j = 0, 1, 2, \dots$, of
`int.from_bytes(sha256(b"insbench.sketch.v1\x1f" + task.encode("ascii") +
b"\x1f" + str(j).encode("ascii")).digest()[:8], "big") % n` (all of $0, \dots,
n - 1$ when $n \le 64$), sorted ascending; the sketch is `{"mean_log":
fsum(log(v)) / n, "values": [v[p] for p in positions]}`
(`leaderboard/ledger.py: sketch(task: str, values) -> dict`). Two files of the
same name *agree* when at least three quarters of the kept values, 48 of 64,
are the same within $10^{-3}$: of $k$ positions at most $\lfloor k/4 \rfloor$
may have $|v_{a,p}/v_{b,p} - 1| > 10^{-3}$ (`sketches_agree`). `mean_log` does
not enter and stays in the sketch for information: one changed prediction in a
row that no sketch keeps moves it as far as one likes. A file whose kept values
are all the same within $10^{-3}$ is never compared, because every constant
prediction of a task estimates the same portfolio mean. `validate` compares
each file of a new submission with the sketches of every result of the suite
(highest revision, not withdrawn) whose `submitter.id` differs from the
author's; `derived_auto` lists each of those results with at least one agreeing
file and the number of these files (§14.9.4). In mode `rescore` it is copied
from the revision that is replaced, without the entries withdrawn since:
computed again, an original would name its later copies. When a maintainer
completes an open reservation (§14.9.2), entries reserved after it are not
compared. The site shows the badge "similar" for it, with the sentence `<n> of
<m> files agree with <id>` as a note of the row, and among equal sort keys the
row follows every row it names.

**What agreement shows** (D-223). It is a finding, not a verdict on where
predictions come from. Measured on open tasks of the practice suites: two
different model classes agree in at most 4 of the 64 positions. `PoissonGLM`
and `PoissonGLMM` are the same model at levels 0 to 2 and agree in all 64. With
all 160,000 training rows of `suite-practice` (without `vehicle_model` and
`postcode`), a `PoissonGLM` with and one without a single noise column agree in
21 to 64 positions on `L3-O01` and in 20 to 55 on `L4-O01`; on `L1-O01` a
`PoissonGLM` fitted on 99 % of the rows agrees with the one fitted on all rows
in 14 positions, and one fitted on 95 % in 7 of them. A LightGBM with another
seed agrees in at most 2. So "similar" means the same or nearly the same model,
which two honest accounts can have. A row without it shows nothing: the 64
positions are public, so a copy with 17 of them changed passes, and so do
averages of entries and copies scaled by more than 0.1 %. The rules page says
so.

**Comments** (D-168). One module builds every comment
(`leaderboard/comments.py`); the bot never posts any other text.

- Every value that came from a submission or from GitHub passes `show()`
  of §14.7.4 and then has each backtick replaced by `'`; such values
  appear only inside one fenced block opened by a line ```` ```text ````
  and closed by a line ```` ``` ````, so no mention, link, image or markup
  of a participant renders. Outside the fence there are only fixed text,
  codes, numbers, dates, and links built by the bot to the pull request,
  the result file on `leaderboard-data` and the site.
- The body is cut at `comment_max_chars` = 20 000 characters *(prov.)*:
  the fence is closed and the line `(cut; the run summary lists every
  problem)` is appended.
- The result comment shows the hidden cell means and spreads per target and the
  open cell means, names the entries of `derived_auto`, and links the record;
  it does not repeat `method`, `authors`, `team`, `description`, `code_url` or
  `paper_url`.

Fixed texts (`{…}` filled by the bot; `{record}` and `{site}` are links):

| Case | Text before the fence | Fence |
| --- | --- | --- |
| scored | `Scored under rules {rules} in run {run_id}. The pull request is closed, not merged: that is the success state. Record: {record}. Table: {site}.` | the cell table, then a line `<n> of <m> files agree with <id>` for each of the first 20 entries of `derived_auto` and `and <k> more entries, listed in the record` |
| rejected | `This head commit was not scored. Fix the problems below and push a new commit; nothing was counted against your scored quota.` | one line per problem, `<code> <message>` |
| deferred | `This submission is queued; it is decided by a later run.` | `<code> <message>`; for E504 one line per reason that holds |
| void | `<code> <message>` of E900, then `. This commit stays in the queue, behind the others; a new commit takes a new place.` | none |
| stale | `Closed: the last check of this pull request ({date}) rejected it or waited for approval, and no new commit followed within {days} days. Push a new commit and reopen the pull request to try again.` | none |

**Stale pull requests.** `plan` hands to `record` every pull
request whose last event in the suite is `rejected`, or `deferred` with
E504, for its current head, older than `stale_days` = 30 *(prov.)* days;
`record` closes it with the stale text and writes no event. A reopened
pull request with the same head is closed again by the next sweep.

#### 14.9.7 The scoring environment

D-163. One composite action,
`.github/actions/scoring-env/action.yml`, used by `suite-hidden.yml`
(job `generate`) and `leaderboard-score.yml` (jobs `validate` and
`score`); it is the only installer in a job that names a key environment.

```yaml
name: Scoring environment
description: Python, dependencies and insbench pinned by hash (spec §14.9.7, D-163); no cache
inputs:
  suite: {description: "suite name; selects leaderboard/env/<suite>.txt", required: true}
  wheel-sha256: {description: "SHA-256 of the wheel of the same run", required: false, default: ""}
runs:
  using: composite
  steps:
    - name: Lock file
      id: lock
      shell: bash
      env: {LOCK: "leaderboard/env/${{ inputs.suite }}.txt"}
      run: |
        python="$(sed -n 's/^# python: //p' "$LOCK")"
        test -n "$python"
        if grep -q '^insbench==' "$LOCK"; then pins=true; else pins=false; fi
        echo "python=$python" >> "$GITHUB_OUTPUT"
        echo "pins=$pins" >> "$GITHUB_OUTPUT"
    - uses: astral-sh/setup-uv@<40-hex>
      with:
        version: "0.12.23"
        python-version: ${{ steps.lock.outputs.python }}
        activate-environment: true
        enable-cache: false
    - name: Dependencies
      shell: bash
      env: {LOCK: "leaderboard/env/${{ inputs.suite }}.txt"}
      run: uv pip install --require-hashes -r "$LOCK"
    - uses: actions/download-artifact@<40-hex>
      if: ${{ steps.lock.outputs.pins == 'false' }}
      with: {name: "insbench-wheel-${{ github.run_attempt }}", path: "${{ runner.temp }}/wheel"}
    - name: insbench from the job wheel
      if: ${{ steps.lock.outputs.pins == 'false' }}
      shell: bash
      env: {WHEEL_SHA256: "${{ inputs.wheel-sha256 }}"}
      run: |  # one command per line: bash -e does not stop at the first part of `a && b`
        set -- "$RUNNER_TEMP"/wheel/*.whl
        test "$#" -eq 1
        test -n "$WHEEL_SHA256"
        echo "$WHEEL_SHA256  $1" | sha256sum --check --strict
        uv pip install --no-deps "$1"
    - name: insbench is not imported from the checkout
      shell: bash
      run: python -c "import os, sys, insbench; sys.exit(insbench.__file__.startswith(os.environ['GITHUB_WORKSPACE'] + os.sep + 'insbench'))"
```

- **Runner**: every job that uses the action runs on `ubuntu-24.04`
  (a test).
- **Lock file** `leaderboard/env/<suite>.txt` (one per suite run in Actions:
  `suite-2027.1`, `suite-practice`), written by `uv pip compile
  --generate-hashes` for Linux x86-64, with the header lines `# python:
  3.12.<z>` (3.12.15, the version that the manifest of `suite-practice` names)
  and `# runner: ubuntu-24.04`, the option `--only-binary :all:`, which keeps
  source distributions and their build back ends out, and every dependency of
  insbench (numpy, scipy, pandas and theirs) pinned by version and hash. Before
  the release it has no `insbench` line and the wheel comes from the job
  `wheel` of the same run (built from the checked-out commit in a job with no
  secret and no environment; its SHA-256 is a job output, checked before the
  install). After the release the pull request "Start 1.0.1.dev0" adds
  `insbench==1.0.0` with the hash of the PyPI wheel (runbook step 24), and the
  built wheel is not used.
- **The wheel** runs beside the key, and whoever builds it can put code into
  it. The job `wheel` of both workflows therefore builds it with `uv build
  --wheel --out-dir "$RUNNER_TEMP/wheel" --build-constraints
  leaderboard/env/build.txt --require-hashes`: hatchling and its dependencies
  are pinned by version and hash in `leaderboard/env/build.txt`, which belongs
  to no suite. The build stops if a package is missing there or has another
  hash, so a new lower bound of hatchling in `pyproject.toml` needs a new file.
- **uv** has the fixed version 0.12.23 in the action and in the job `wheel`.
  Not verified: whether the pinned `setup-uv` knows the checksum of that
  version and so checks the download; its input `checksum` is not set.
- **No caches**, no `actions/setup-python`, no build back end in a job
  that holds the key; insbench is never imported from the checkout: the
  sparse checkouts of §14.9.2 leave no `insbench/` in the working
  directory, and the last step fails if insbench was imported from it.
- The truth step and `insbench suite build --hidden` refuse to run when
  `insbench.__version__` differs from the definition's `generator`
  (D-159, D-164, §14.5); the truth gate (D-162, §14.6) catches a changed
  numerics library.
- `submission-check.yml` and `suite-open.yml` do not use the action
  (they hold no key and test the checked-out code).

#### 14.9.8 The `Forge` protocol

`leaderboard/forge.py`, standard library only. Every access of the
leaderboard to GitHub goes through it; a failure raises
`ForgeError(message, status=None)` (mapped to E499 inside a per-pull-request
block). Its subclass `ForgeUnavailableError` says nothing about the pull
request at hand and never leads to E499 (§14.9.2): no answer; status 401, 403
or 429; a status of 500 or more while `GET /repos/{o}/{r}` fails too; no
workflow `submission-check.yml`; a `git fetch` that fails while `git
ls-remote` fails too; a failing `git init` or a full disk; the requests of
`plan` used up.

```python
@dataclass(frozen=True)
class PullRequest:
    number: int
    state: str  # "open" | "closed"
    draft: bool
    head_sha: str  # 40 lower-case hex
    head_repo: str | None  # "owner/name"; None when the fork is gone
    user_login: str
    user_id: int
    author_association: str
    labels: frozenset[str]
    created_at: datetime  # aware, UTC
    # changed files as GitHub counts them; None in the list of open pull requests
    n_files: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class ChangedFile:
    path: str
    status: str  # added, removed, modified, renamed, copied, changed, unchanged


@dataclass(frozen=True)
class CheckRun:
    run_id: int
    head_sha: str
    head_repo: str | None
    actor_login: str
    status: str
    conclusion: str | None
    created_at: datetime  # aware, UTC


@dataclass(frozen=True)
class TreeEntry:
    mode: str  # "100644", "100755", "120000", "160000", "040000"
    kind: str  # "blob", "tree", "commit"
    object_id: str
    name: str  # raw bytes of ls-tree -z, decoded with errors="surrogateescape"


class Forge(Protocol):
    # base main, oldest first, every page
    def open_pull_requests(self) -> Iterator[PullRequest]: ...
    def pull_request(self, number: int) -> PullRequest: ...
    # of the current head; at most limit, and never more than 3000
    def changed_files(self, number: int, limit: int = 3000) -> list[ChangedFile]: ...
    # runs of submission-check.yml, event pull_request, for the head of each pull request, the
    # newest first; a number that is missing: they could not be read
    def check_runs(self, pulls: Sequence[PullRequest]) -> dict[int, list[CheckRun]]: ...
    # a job with started_at and a runner name exists
    def job_started(self, run: CheckRun) -> bool: ...
    def account_created(self, login: str) -> datetime | None: ...
    # None: the branch does not exist
    def branch_head(self, name: str) -> str | None: ...
    # bare filtered fetch, ls-tree -z
    def fetch_tree(self, head_sha: str, directory: str) -> list[TreeEntry]: ...
    # None: not transferred (204,800 bytes or more)
    def blob_size(self, entry: TreeEntry) -> int | None: ...
    # refuses a blob above limit
    def read_blob(self, entry: TreeEntry, limit: int) -> bytes: ...
    def comment(self, number: int, body: str) -> None: ...
    def close(self, number: int) -> PullRequest: ...
    def reopen(self, number: int) -> PullRequest: ...
```

- `GitHubForge(repository: str, token: str, *, workdir: Path, api: str =
  "https://api.github.com", git: str = "https://github.com", keep: int = 0)`:
  REST through `urllib.request` with `Accept: application/vnd.github+json` and
  the API version header; git over HTTPS into bare repositories under `workdir`
  (the commands of §14.9.2); `check_runs` and `job_started` as below;
  `account_created` uses `GET /users/{login}`; `branch_head` uses `GET
  /repos/{o}/{r}/git/ref/heads/{name}`, and `git ls-remote` when the REST
  interface is not available, so that a run whose requests are used up can
  still record. `keep` is the number of requests of the hour that this object
  leaves unused (300 *(prov.)* in `plan`). A read is tried three times, a write
  once. The token stays with GitHub: redirects are refused, further pages are
  read on the API host only, and git gets the token through `GIT_CONFIG_*`
  variables, never as an argument. Tested against JSON fixtures written by hand
  from the documented format, not recorded, and without network: pagination,
  `action_required` runs are not completed, a run without a started job,
  `head.repo` null, a closed pull request read again. The behaviour against
  GitHub itself is not verified before the practice round.
- `check_runs` lists `GET
  /repos/{o}/{r}/actions/workflows/submission-check.yml/runs`, 100 runs a page,
  with at most 200 requests *(prov.)* in all: one listing of every run of the
  workflow if it has no more pages than there are pull requests, and at most
  100 pages; if it has more, or if a new run moved the pages while they were
  read, one listing per head commit (`head_sha=<head>&event=pull_request`), the
  pull requests that were opened first and the first of every account before
  the others. Anyone can make runs for a public commit; if they do not fit on
  one page, the runs of the author are asked for alone (`actor=<login>`).
  `job_started` reads `GET /repos/{o}/{r}/actions/runs/{id}/jobs`; `plan` asks
  it for at most 5 completed runs per pull request, until one has a started
  job.
- `LocalForge(root: Path)`: `root/base.git` (a bare repository, made by the
  caller, whose `refs/heads/main` stands for `main` and `refs/pull/<n>/head`
  for pull requests), `root/pulls/<n>.json` (the fields of `PullRequest` and
  the changed files), `root/runs/<run_id>.json` (the fields of `CheckRun` and
  `job_started`), `root/accounts.json` (login → creation time),
  `root/comments/<n>.jsonl` (one JSON string per comment). Same semantics as
  `GitHubForge`, including the filter on the size of a blob.

#### 14.9.9 The site

`python -m leaderboard.build_site --results DIR --amendments DIR --rules DIR
--suite NAME --out DIR [--ledger-commit SHA] [--repository OWNER/NAME]`,
standard library only. It reads the result records of the suite (highest
revision per submission), the amendments and the rules file, and writes into
`--out`:

- `index.md`: the leaderboard page of the mkdocs site
  (`docs/leaderboard/index.md`), whose tables are raw HTML block elements
  written by the script, pre-sorted (§14.8.3), with no JavaScript and no
  external resource in the tables; below them the reading rules, the notes of
  the rows, the withdrawn pull requests (`Pull request <N>, <date>: <reason>`,
  the reason one of the sentences of §14.9.5; no link, no submission id, no
  text of the participant), the rules version, the build time and the ledger
  commit;
- `leaderboard.csv` and `leaderboard.json` (`{"schema": 1, "suite",
  "rules", "built_at", "ledger_commit", "rows": [...]}`): the same rows for
  reuse, in the order of the frequency table and without withdrawn entries.

The amendments are applied while the rows are made, and the three files are
written from the same rows, so a redaction holds for all of them. The numeric
account id is in none. `--repository` (default: the variable
`GITHUB_REPOSITORY`) is needed for the links to pull requests, records and the
ledger commit; without it they are plain text. The build time is
`SOURCE_DATE_EPOCH` if that variable is set, else the clock. An empty
`--ledger-commit` means that there is no ledger yet. A refused file or
argument gives exit 2 and one line `build_site: <file>: <reason>`, and nothing
is written.

With no results directory it writes a page that says `No results yet.`,
so the site builds on every checkout. `docs/leaderboard/index.md` is
committed as that placeholder and overwritten only in workflow checkouts;
`docs/leaderboard/leaderboard.csv` and `.json` are in `.gitignore`.

Columns per target table: rank; method (linked to the pull request), authors;
badge `code` linked to `code_url` and `paper` to `paper_url`; declared track
and the badges `derived` (`derived_from` is not empty) and `similar`
(`derived_auto` is not empty, withdrawn entries left out; a note of the row
says how many files agree with which entry); `L0` … `L4T` (hidden `mean ± sd`,
`*k` when `n_floored` = k > 0, the mark on the header); sort key; open; open −
hidden ± its standard error; submitted by (login and the number of scored
submissions of the account in the suite); `scored_at`; suite, rules, insbench
and numpy of the scorer. `team` stands beside the authors; `description` is
only in the CSV and the JSON. Below each table one folded `<details>` block per
cell holds the view of that cell (§14.8.3), again with every entry.

Keys of a row in `leaderboard.json`: `submission_id`, `revision`, `reference`,
`rank` (or null), `method`, `authors`, `team`, `description`, `code_url`,
`paper_url`, `track` (after a `retrack`), `declarations`, `derived`, `similar`,
`derived_auto` (as in the record, without withdrawn entries), `n_files`,
`scores` (as in the record), `summary` (target → `sort_key`, `open`,
`open_minus_hidden`, `open_minus_hidden_se`), `pull_request`, `login`,
`scored_submissions`, `scored_at`, `suite`, `rules`, `insbench`, `numpy`,
`notes` (list of `text`, `date`, `issue`). The CSV has the same rows: these
keys as columns, with `declarations` reduced to `derived_from` and
`derived_auto` written as `<id>:<files>`, separated by spaces, then per target
`<target>.<summary key>` and
`<target>.<cell>.{hidden,open}_{mean,sd,n_worlds,n_floored}`. In both files a
withdrawn id in `declarations.derived_from` reads `[withdrawn]`.

**Escaping.** In every string from a submission, an amendment or GitHub,
control, format, surrogate, private-use and unassigned characters and U+2028
and U+2029 are first spelled out as their Python escape (`\u202e`), so that no
text is hidden or reordered; U+200C and U+200D stay between two letters. On the
page every ASCII punctuation character but `.`, `,` and `-` is then a character
reference (no math, code, snippet or template processing of submitted text by
mkdocs extensions), and the text stands in `<bdi>`. The tables and lists carry
`data-search-exclude`, so the search index of the site holds no submitted text.
Markdown is never generated from submitted text. A URL becomes a link only if
it matches the pattern of §14.7.2 and its host is in `link_hosts` of the rules
file, with `rel="nofollow noopener noreferrer"`; an https URL on another host
is printed escaped and unlinked, and a value that does not match the pattern is
replaced by `[not an https URL]` in all three files. **JSON**: `<`, `>` and `&`
are written as `\u003c`, `\u003e` and `\u0026`. **CSV**: `csv.writer` with
`QUOTE_MINIMAL`; every text cell (a value from a submission, an amendment or
GitHub) that begins with `=`, `+`, `-` or `@` gets the prefix `'`; the rule
also holds after white space and quotation marks, for the full-width forms of
the four characters, and after `;`, which separates cells in locales with a
decimal comma (not tried with a spreadsheet program); numeric cells are the
`repr` of the rounded float and are never prefixed.

**`pages.yml`** (D-169; package DOCS). Triggers of §14.9.1, with the
fallback written but commented out:

```yaml
  # schedule:                        # fallback if workflow_run does not fire after a
  #   - cron: "11 6 * * *"           # scheduled or event-started sweep
```

`permissions: {}`; `concurrency: {group: pages, cancel-in-progress:
false}`. Job `build` (`ubuntu-24.04`, `contents: read`, `pages: read`):
checkout of the event's ref (`main` for push and `workflow_run`; a dispatch from another branch builds it and `deploy` is skipped, D-205); the step "Ledger branch" asks GitHub whether the branch `leaderboard-data`
exists (`GET /repos/{o}/{r}/git/matching-refs/heads/leaderboard-data`, an empty
list if not), and only if it does it is checked out at `ledger`; a failure of
the question or of the checkout stops the job, so that an empty table never
replaces a filled one; on a `workflow_run` event a step reads the
deployed `leaderboard/leaderboard.json` (the URL from `GET
/repos/{o}/{r}/pages`, field `html_url`) and sets `skip=true` when its
`ledger_commit` equals `git -C ledger rev-parse --verify -q HEAD`; any failure of
that step means "deploy". Unless `skip`: install, `python -m
leaderboard.build_site --results ledger/leaderboard/results/$LB_SUITE
--amendments leaderboard/amendments --rules leaderboard/rules --suite
"$LB_SUITE" --out docs/leaderboard --ledger-commit "$(git -C ledger
rev-parse --verify -q HEAD 2>/dev/null)"` (empty when the ledger branch does
not exist yet; plain `rev-parse HEAD` prints the word `HEAD` in an empty
checkout) with `LB_SUITE: ${{ vars.LEADERBOARD_SUITE
|| 'suite-2027.1' }}`, `mkdocs build --strict`, upload of the Pages
artifact. Job `deploy` (`pages: write`, `id-token: write`, environment
`github-pages`) runs if `build` did not skip and the guard of §14.9.1
holds. The scoring workflow holds no Pages permission, and the deploying
workflow names no key environment; a failed site build does not turn a
scoring run red. The chain `Submission check` → `Leaderboard scoring` →
`Site` is three `workflow_run` levels, within GitHub's limit.

#### 14.9.10 The suite workflows

Package WF; commands and options of `insbench suite` as in §14.6.

**`suite-open.yml`** (`Suite (open)`; no secret; it tests that the checked-out
code reproduces the suite; gate G5 with `suite-hidden.yml`). `concurrency:
{group: suite-open-${{ github.event.pull_request.number || github.run_id }},
cancel-in-progress: true}`: a new push to a pull request replaces the run
before it, and every other run is on its own, so that a push to `main` never
cancels a run that G5 counts. Job `reproduce`, `strategy.fail-fast: false`,
matrix {`ubuntu-24.04`, `macos-15`, `windows-2025`} × {Python 3.11 with
`--resolution lowest-direct`, Python 3.14 with `--resolution highest`}, 45
minutes *(prov.)*: checkout; `astral-sh/setup-uv` (`enable-cache: false`,
`activate-environment: true`); `uv pip install --resolution <r> -e .`; a step
that prints the versions of Python, numpy, scipy and pandas and the processor;
`python -m insbench suite verify --suite suite-practice --regenerate --all
--key-file leaderboard/practice.key`; `python -m insbench suite verify --suite
suite-2027.1 --regenerate --open`, on `pull_request` with `--tasks L0-O01
L1-O01 L2-O01 L3-O01 L4-O01 L4T-O01`, one task per cell (the option list is
chosen by a step that reads `GITHUB_EVENT_NAME`, not by event text in `run:`).

**`suite-hidden.yml`** (`Suite (hidden)`; `concurrency: {group:
suite-hidden, cancel-in-progress: false}`; env `SUITE: ${{ inputs.suite
|| 'suite-2027.1' }}`, `MODE: ${{ inputs.mode || 'verify' }}`):

| Job | Needs | Permissions, environment | Steps |
| --- | --- | --- | --- |
| `wheel` | — | `contents: read` | as in `leaderboard-score.yml` |
| `generate` | `wheel` | `contents: read`; the environment expression of §14.9.1; 90 minutes *(prov.)* | checkout of `main` (sparse `leaderboard`, `.github/actions`); the composite action with `suite: ${{ env.SUITE }}`; the step "Manifest status" without key: in mode `verify` it prints `manifest not complete`, also into the summary of the run, and the job ends green without a check when the package manifest is not `complete`; the step **Hidden suite** (the only step with `INSBENCH_SUITE_KEY`): mode `build`: `python -m insbench suite build --suite "$SUITE" --all --archives --out "$RUNNER_TEMP/dist" --lock "leaderboard/env/$SUITE.txt" --commit "$GITHUB_SHA" --base-url "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/releases/download/$SUITE/" --key-env INSBENCH_SUITE_KEY --quiet` (which refuses as D-164 says); mode `verify`: `python -m insbench suite verify --suite "$SUITE" --hidden --regenerate --key-env INSBENCH_SUITE_KEY --quiet` (rows, column names, column digests and JSON digests of every regenerated hidden file against the committed manifest, §14.6.8; never bytes; no download); mode `build`, without key: `python -m insbench suite verify "$RUNNER_TEMP/dist" --suite "$SUITE" --all --files --manifest "$RUNNER_TEMP/dist/manifest.json"`, then upload `suite-public-<attempt>` (7 days): the archives, `manifest.json`, `postcodes-2000.csv.gz` and `README.txt`, exactly the assets of the release |
| `draft-release` | `generate` | `contents: write`; no environment, no secret; `if: ${{ github.ref == 'refs/heads/main' && inputs.mode == 'build' }}` (GitHub does not allow the context `env` there); 30 minutes *(prov.)* | download `suite-public-<attempt>`; `gh release create "$SUITE" --repo "$GITHUB_REPOSITORY" --draft --target "$GITHUB_SHA" --title "$SUITE" --notes "$SUITE" dist/*.zip dist/manifest.json dist/postcodes-2000.csv.gz dist/README.txt` with `GH_TOKEN: ${{ github.token }}`; the owner publishes the draft (runbook step 22) |

On a public repository a workflow artifact is readable by any signed-in
user, so starting a build of `suite-2027.1` is the publication of its
hidden files; the environment `suite-2027-1-build` makes it the owner's
approval click (D-164).

#### 14.9.11 Threats

What one hostile pull request, account or group of accounts can do:

| Attack | Effect under this design |
| --- | --- |
| Changed workflow files or code in the pull request | They run only in `submission-check.yml` (no secret, read token). The sweep rejects the pull request (E401); privileged jobs run the files of `main` |
| A poisoned artifact or output of the untrusted run | None is read: `queue`, `reserved`, `results` and the wheel are written and read inside one run of the trusted workflow; the conclusion of the check run is not trusted, only the existence of a completed run of the right author and head repository |
| Oversized files, too many files | the count of changed files first; blobs of 204,800 bytes or more are never transferred, and a fetch writes at most 128 MiB *(prov.)*; exact sizes before any content is read |
| Another head commit while the rules are applied | the pull request is read again after its file list and must have the same head; `reserve` requires the validated head after the close |
| Malformed files | `submission.json`: size cap, duplicate-key and constant hooks, exact key set and types; `.npy`: exact length and header equality, then `frombuffer`; no other parser exists |
| Odd names, path traversal | names compared as exact strings (from `ls-tree -z`) with the set derived from the manifest; the bot writes files under its own names; names are printed through `show()` |
| Script injection through title, branch or metadata | no event text in a `run:` block; JSON built by `json.dumps`; comments fenced and sanitised (§14.9.6); the site escaped (§14.9.9) |
| Mentions, links, images or huge bodies in comments | every participant value is inside a fence, `show()`-cut to 80 characters; body cut at 20 000 *(prov.)*; the result comment does not repeat free text |
| Exfiltration of the key through logs | no pull-request byte is executed or imported where the key is; the key is in one step, which reads no submission and no ledger record and prints one fixed line; truth tables live in `$RUNNER_TEMP` for two steps and are deleted under `always()`; never uploaded |
| Truth through error messages or timing | validation is complete before the key exists in any process; after the key only E900 exists; `task_score` is total on validated input; the run time is the regeneration of the queued cells |
| A stalled queue: many pull requests of one account, stale ones, a head commit that fails `fsck` or always ends void, a deleted fork, an API error | paging over all open pull requests, terminal events dropped before any call; the accounts take turns, heads that ended `void` come after the others and heads without a completed check run after these (§14.9.2); every per-pull-request block maps an exception to E499, while an outage of GitHub or of the runner rejects nobody (§14.9.2); stale rejected and E504 pull requests closed after 30 days *(prov.)* |
| Passing the approval gate: an expired approval run, a head commit shared with an approved pull request | E504 requires a completed run of the same head repository and actor with a started job; accounts younger than 30 days *(prov.)* need a maintainer's label; a deleted author gets E499 |
| A free look at a Score before the quota is debited | `reserve` closes the pull request and writes the counting event before `score` runs |
| Copying the top entry with tiny changes | E405 for identical files; the sketch sets `derived_auto` (badge "similar") when three quarters of the kept predictions agree; not caught, and stated so: averages, copies scaled by more than 0.1 %, copies with more than a quarter of the 64 public positions changed |
| Overtaking: the public files of a waiting pull request handed in first under another account | the place in the queue is the first check run of the present head commit, so an old draft that receives the files is behind; a candidate waits for one with an earlier place whose files agree. Residual: while the first run of a new contributor waits for approval (E504), a copy whose check has completed can be scored first, and the original gets E405, which is final for its head commit. Then a maintainer withdraws the copy and the author pushes a new commit |
| Marking the entry of somebody else as a copy | nobody can plant a file that agrees with later honest ones, except by handing in a model that others will fit too; constant files are not compared, the text gives the number of agreeing files and no verdict, and a withdrawn entry is compared with nothing |
| Many pull requests or accounts | each head commit is decided once; the accounts take turns; E503 after 10 rejections in 7 days, before a file is listed (one comment per head commit remains); E502 bounds the scored submissions per day over all accounts; §14.8.7 bounds what selection and probing gain. Residual: every further account has a turn of its own, and 20 accounts older than 30 days that each close a pull request between `validate` and `reserve` fill a run without a slot debited |
| A practice round spending real quota or breaking the MAC check | events, quotas, E404, E405 and `verify_ledger` are scoped to the suite |
| Forged or edited ledger records | need write access; the MAC is verified at every sweep and a mismatch stops scoring; jobs refuse non-additive commits; the branch ruleset blocks force pushes and deletion |
| Cache poisoning across workflows | no cache in any workflow that names a key environment |
| Unpinned code in the key-holding job | the wheel is built in a job without secrets, by a build back end pinned by hash (`leaderboard/env/build.txt`), and installed by hash; dependencies by hash, never as source distributions; no build back end, no `setup-python`, no checkout of `insbench/` where the key is |
| A wrong world or a drifted environment | the truth gate of D-162 fails closed: E900, `void`, nothing published |
| API requests used up by large pull requests or many check runs | at most one changed file more than the limit of E103 is read, the check runs are listed with at most 200 requests *(prov.)*, the jobs of at most 5 runs per pull request are looked up, and `plan` leaves 300 requests *(prov.)* to the later jobs; not measured against GitHub |
| Formula injection through the CSV | the prefix rule |
| Anyone with write access to the repository | can change `main` and so the privileged workflow; the environment branch rule stops branch workflows, not a merged change. Left open by design: `main` needs review (ruleset, CODEOWNERS on `.github/`, `leaderboard/`, `insbench/suite/`) |

#### 14.9.12 The rehearsal

`python -m leaderboard.rehearsal --workdir DIR [--suite suite-tiny|suite-practice] [--keep]`
(default `suite-tiny`) plays participant, bot and site on one
machine with `LocalForge` and the public practice key
(`leaderboard/practice.key`); it stands in for the acceptance of the
overview ("an external participant submits without help") until the
practice round in public (X10), and it is reported as "rehearsed", never
as "accepted". It runs, each step a separate process with its own
environment (the key only in the environment of `truth`):

1. **Suite**: `insbench suite build --all --archives` of the suite with the
   practice key into `DIR/release/` and `insbench suite verify` of it.
2. **Participant**: `DIR/base.git` with the working tree's `leaderboard/`,
   `.github/` and `insbench/suite/data/<suite>` as `main`, with four
   differences: `scored_per_utc_day` is raised from 3 to 20, because the round
   scores more entries in one day than the rules allow; `suite-tiny` gets the
   rules of `suite-practice` under its own name; a stand-in replaces
   `leaderboard/env/<suite>.txt` if there is none; amendments are left out,
   because they name results that this ledger does not have. Fits `Null` and
   `PoissonGLM` per task on `load_part` (C1), `PoissonGLM` without
   `vehicle_model` and `postcode` and on at most the first 40,000 training
   policies; `write_predictions`; `insbench suite finalize` with `--licence
   CC0-1.0` and every `--declare`; `insbench suite check-submission
   --score-open`; a commit on a branch registered as a pull request with a
   completed check run.
3. **Hostile and edge cases**: an invalid directory (one wrong size, one extra
   file); a fourth scored submission of one account (E501); 25 stale rejected
   pull requests ahead of a valid one (they share one head commit, that of
   `main`, because `plan` decides them from the ledger alone); a head commit
   that fails `fsck` (E499); a pull request whose fork is gone (`head_repo`
   null, E499); a pull request whose check run belongs to another author
   (E504); an account younger than 30 days without and with the label; a method
   name and a description with markup, a mention and a backtick fence; a
   near-copy of the reference row's files with one prediction in ten halved and
   the others changed by up to 0.02 % (`derived_auto`, badge "similar", the
   sentence in the comment and on the page). Together 38 pull requests.
4. **Bot**: `sweep plan`, `sweep validate`, `sweep reserve`, `sweep truth`,
   `sweep score`, `record`, with the arguments of the workflow steps (`LB_ENV`
   is empty for `suite-tiny`, which has no environment on GitHub), in three
   runs: one in mode `reference` that scores a row of the maintainers; then,
   after 25 rejections dated 40 days back are appended to the ledger, the sweep
   over all cases; then a second sweep.
5. **Site**: `build_site` on the local ledger.

It asserts: each scored result equals `Task.evaluate*` on the regenerated
tasks, floored, averaged and rounded; predictions equal to the true values
score 1.00 with sd 0.00; every hostile case gets its code and the valid pull
request behind the 25 stale ones is scored; the second sweep writes nothing;
every ledger commit only adds files; `verify_ledger` passes and detects one
flipped bit at about 64 positions spread over a result file; no output of any
step and no file outside `DIR/truth` contains the key, the MAC key, a task key,
a derived seed in decimal or hex, or the digits of a truth value or of an
unrounded hidden Score; every comment keeps participant text inside its fence;
the HTML and CSV hold the escaped and prefixed forms.

The search for digits looks for the first 12 digits of a truth value (15
inside `DIR/release/`) and the first 10 of a Score, cut and rounded: the
sketch of a published record holds the float32 image of a prediction, which
agrees with a true value in about 7 digits. A number printed with fewer
digits is not found. `exposure` is not searched, because most of it is
published, and `leaderboard/practice.key` itself is exempt.

Exit 0: rehearsed; 1: a step or a check failed, and DIR is kept; 2: invalid
arguments, such as a DIR that is not empty. Without `--keep` DIR is emptied
after a success. The rehearsal shows nothing about GitHub itself:
permissions, environments, artifacts, approvals and the API.

Runtime, measured on a 10-core Apple laptop shared with other runs, not idle:
`suite-tiny` (in the fast set) 61 s and 93 s in two runs, largest process 0.74
GB; `suite-practice` (under `--runslow`) 234 s at a load average of about 9,
largest process 1.12 GB, 720 MB of disk, before the queue and agreement rules
of D-223 and not repeated since.

#### 14.9.13 Tests

| File (package) | Proves |
| --- | --- |
| `tests/suite/test_submission.py` (SUBMIT) | every rule of §14.7 and every message E101-E309 by a minimal bad input (exact text); `npy_header(n)` equals `numpy.lib.format.write_array_header_1_0` for the lengths of §14.7.1 at both ends of the numpy range; float32 bounds; `write_predictions` reorders by id, refuses a non-permutation and a wrong id digest, writes atomically; round trip write → read; hypothesis: arbitrary bytes and mappings raise only `SubmissionError` and never reach `numpy.load` or `pickle` (both monkeypatched to fail); no message depends on the truth or the key |
| `tests/suite/test_scoring.py` (SUBMIT) | `task_score` equals `Report.score` of `Task.evaluate*` to $10^{-12}$ on open tasks of `suite-tiny` at levels 0-4 and the three targets; the truth scores 1; floor, mean, sd ($n - 1$), `n_floored`, half-even rounding equal to `round`; keys are cell labels and `L4`, `L4T` are distinct; hypothesis: range-limit predictions against extreme truths give a finite Score and no warning; the result holds only the published fields |
| `tests/suite/test_cli.py` (CLI) | `pack`, `finalize` (missing `--declare`, `--licence` required, refresh keeps fields), `check-submission` (exit 0, 1, 2; `--json`; `--score-open`), `score` (exit 3 prints only E900; a key is never accepted as an argument value) on `suite-tiny`; `--help` says provisional |
| `tests/leaderboard/test_sweep.py` (LB) | with `LocalForge`: every transition of §14.9.3; E401-E405, E499, E501-E504 at the window edges; reserve before score (a pull request reopened after reservation still costs a slot); a moved head at `reserve`; idempotence; the 20-candidate cap; the order of the queue (places, turns, `void` heads, heads without a completed run); E503 before the files are listed; candidates that wait for an earlier one with agreeing files; withdrawn entries; `LB_SKIP`; the stale rule; `n_decided` from `validate`; the variable-pair check; `truth` and `score` print only their fixed lines and map any exception (a truth source that raises with a secret in its message) to E900 |
| `tests/leaderboard/test_ledger.py` (LB) | canonical JSON stable; event, result, rules and amendment schemas; append-only refusal; MAC verify, tamper detection, other suites not read; the sketch and agreement rule at its edges (48 of 64, constant files); the fixed reasons of `withdraw` |
| `tests/leaderboard/test_comments.py` (LB) | hostile strings (mentions, links, images, fences, control and bidirectional characters, 32 kB values) stay inside the fence and are cut; the body cut |
| `tests/leaderboard/test_build_site.py` (LB) | ordering, ties, incomplete rows, the three tables, open − hidden, amendments (each action), revisions, the mark and "mark pending"; `<script>`, `javascript:` and off-list hosts appear escaped or unlinked; the CSV prefix rule; an empty ledger builds |
| `tests/leaderboard/test_forge.py` (LB) | `GitHubForge` against hand-written fixtures (§14.9.8); `LocalForge` equals it on the same scenario; outages and faults of one pull request are told apart; the bounds on lookups, fetches and listings; one listing of all check runs or one per head commit |
| `tests/leaderboard/test_quotas.py` (LB) | E501-E504 (age) and the stale rule as functions of events, rules file and time, one second on either side of the window edges |
| `tests/leaderboard/test_budget.py` (LB) | the bounds on the API requests of `plan`, and that `plan` leaves requests for the later jobs |
| `tests/leaderboard/test_stdlib.py` (LB) | the standard-library-only modules import under a hook that refuses `numpy`, `pandas`, `scipy`, `insbench` |
| `tests/leaderboard/test_rehearsal.py` (LB) | §14.9.12 (`suite-tiny` fast, `suite-practice` slow) |
| `tests/test_baseline_runner.py` (BASE) | the rows and their targets; the declarations; the files of `finalize` pass `read_submission`; refused and unconverged fits; stale files of another suite, code or data are refused; no world outside 0-99 is built; the page is a function of `open_scores.jsonl`; all rows on `suite-practice` (slow) |
| `tests/test_workflows.py` (WF) | parses every workflow with PyYAML (never skipped, D-183) and holds it against 22 rules, each shown to work by a broken copy of a workflow: the table of §14.9.1 (triggers, top and job permissions, environments, guards, whose conditions are also evaluated for the cases that matter by a small reader of the expressions, which was not compared with GitHub's own); `INSBENCH_SUITE_KEY` in exactly one step of one job per workflow, and in no other file; `jobs.score.environment` is exactly `${{ vars.LEADERBOARD_ENV }}`; no `pull_request_target`, no checkout of a pull-request ref, no cache, no `actions/setup-python` in a key workflow; the composite action is the only installer in jobs with a key environment; those jobs run on `ubuntu-24.04`; sparse checkouts without `insbench/` in `validate` and `score`; the credentials of the ledger checkouts; no `${{ github.event` or `head_ref` in a `run:`; every `uses:` has a 40-hex ref; fixed runner labels and timeouts; what each artifact is called and holds, and that every download has an upload; the contexts that GitHub allows at a place; `pages.yml` has the `workflow_run` trigger, the commented `schedule`, no key environment, and `continue-on-error` on the ledger checkout. It also runs the shell steps with stand-ins for `uv`, `gh` and insbench, and checks the lock files: header, a hash for every package, the dependencies of `pyproject.toml`, the build back end |

### 14.10 Public interface at 1.0 and card schema 5

Decisions: D-175 (owner-approved: the whole interface bundle, the breaking
items included, and the declaration of internal modules), D-178 (card
schema 5), D-176 (§14.11), D-039, D-060, D-150. The public Python API of
major 1 is exactly two export lists, `insbench.__all__` and
`insbench.baselines.__all__` (stable), plus the namespace `insbench.suite`
(provisional). Type annotations of stable names are part of the contract
(the package ships `py.typed`). Everything below holds from `1.0.0.dev0` on;
the snapshot of §14.10.5 pins it.

#### 14.10.1 Stable names

`insbench.__all__` has 15 entries: 14 names and `__version__`, in this
sorted order: `Calibration`, `Card`, `Ceilings`, `Dataset`, `Report`,
`ReproducibilityWarning`, `Task`, `WorldError`, `__version__`, `evaluate`,
`evaluate_pure_premium`, `evaluate_severity`, `list_levels`, `make_task`,
`postcode_table`. `insbench.baselines.__all__` has 12 names, unchanged
since 0.4. Both pins of the top-level list change together:
`tests/test_api.py` and `tests/test_package.py:10-23`.

| Name | Kind | Signature at 1.0 | Notes |
| --- | --- | --- | --- |
| `make_task` | function | `make_task(level: int = 0, *, n_policies: int = 100_000, dgp_seed: int = 0, seed: int = 0, overrides: Mapping[str, object] \| None = None) -> Task` | unchanged; seeds may be Python or numpy integers, not `bool` (`check_seed`); raises `TypeError`, `ValueError`, `NotImplementedError`, `WorldError`; calls `check_numpy()` once before any draw and may warn `ReproducibilityWarning` (§14.11.4) |
| `list_levels` | function | `list_levels() -> pd.DataFrame` | columns `level, name, since, available, structure, description`, then one per knob in `KNOB_NAMES` order (30 with `world_structure`, §14.2); columns may be added in a minor release, select them by name |
| `postcode_table` | function | `postcode_table(n_postcodes: int) -> pd.DataFrame` | unchanged (D-088) |
| `Task` | class | constructor internal | members in §14.10.3; identity equality, hashable |
| `Dataset` | class (frozen dataclass) | `Dataset(policy_id, X, exposure, claim_count, claims=None, start_date=None)`; field annotations `policy_id: NDArray[np.int64]`, `X: pd.DataFrame`, `exposure: NDArray[np.float64]`, `claim_count: NDArray[np.int64] \| None`, `claims: pd.DataFrame \| None`, `start_date: NDArray[np.datetime64] \| None` | the only public constructor among the data classes; field order frozen; `claim_count` has no default and may be `None` (§14.10.2) |
| `Report` | class (frozen dataclass) | constructor not covered | 15 fields and `to_dict()` (§14.10.3) |
| `Calibration` | class (frozen dataclass) | constructor not covered | re-export of `insbench.metrics.Calibration`, the type of `Report.calibration` |
| `Ceilings` | class (frozen dataclass) | constructor not covered | 6 fields and `to_dict()` |
| `Card` | class (frozen dataclass) | constructor not covered | schema 5 (§14.10.6) |
| `WorldError` | exception | `class WorldError(RuntimeError)` | re-export of `insbench.components.WorldError` (defined in `insbench/components/_numerics.py`, `__module__` unchanged); raised by `make_task` when a world cannot be built |
| `ReproducibilityWarning` | warning | `class ReproducibilityWarning(UserWarning)` | defined in `insbench/_numpy.py` (§14.11.4) |
| `evaluate` | function | `evaluate(pred_rate: ArrayLike, /, *, lambda_true: ArrayLike, exposure: ArrayLike, claim_count: ArrayLike) -> Report` | re-export of `insbench.metrics.evaluate`, whose prediction becomes positional-only; every keyword is required |
| `evaluate_severity` | function | `evaluate_severity(pred_severity: ArrayLike, /, *, mu_true: ArrayLike, lambda_true: ArrayLike, exposure: ArrayLike, claim_count: ArrayLike, claim_policy: ArrayLike, claim_amount: ArrayLike) -> Report` | as above; `claim_policy` is the position (0 to $n-1$) of each claim's policy, `claim_amount` its amount |
| `evaluate_pure_premium` | function | `evaluate_pure_premium(pred_premium: ArrayLike, /, *, pp_true: ArrayLike, exposure: ArrayLike, claim_count: ArrayLike, total_amount: ArrayLike, power: float = 1.5) -> Report` | as above |
| `__version__` | `str` | PEP 440 | §14.11.1 |

`ArrayLike` is `numpy.typing.ArrayLike`. The three top-level scorers take
every array by position (a pandas `Series` index is ignored); the caller
aligns rows by `policy_id`; `exposure` is the clean exposure. On the clean
test part of a task, `insbench.evaluate(p, lambda_true=..., exposure=...,
claim_count=...)` equals `task.evaluate(p, on=test)` as `Report` (likewise
for severity and pure premium; test at levels 0, 2 and 4 with `dgp_seed` 0,
equality of `Report`). There is no form without claims (optional
arguments wait for a consumer in 1.x).

`insbench.baselines` (12 names):

| Name | Kind | Signature at 1.0 |
| --- | --- | --- |
| `Model` | `runtime_checkable` protocol | `fit(self, data: Dataset) -> Self`; `predict(self, data: Dataset) -> NDArray[np.float64]` |
| `FrequencyModel` | `runtime_checkable` protocol | as `Model`; the prediction is an annual claim frequency |
| `Null` | class | `Null(*, target: str = "frequency")` |
| `Oracle` | class | `Oracle(task: Task, *, target: str = "frequency")` |
| `PoissonGLM` | class | `PoissonGLM()` |
| `PoissonGAM` | class | `PoissonGAM(*, n_knots: int = 6)` |
| `GammaGLM` | class | `GammaGLM()` |
| `PoissonGLMM` | class | `PoissonGLMM(*, spatial: bool = True)` |
| `LightGBMPoisson` | class | `LightGBMPoisson(**hyperparameters: Any)` (was `**params`); the allowed keys and value checks are unchanged (D-044) |
| `LightGBMTweedie` | class | `LightGBMTweedie(**hyperparameters: Any)` (was `**params`) |
| `coefficient_recovery` | function | `coefficient_recovery(task: Task, model: PoissonGLM \| GammaGLM \| None = None, *, target: str = "frequency") -> CoefficientRecovery` |
| `CoefficientRecovery` | class (frozen dataclass) | constructor not covered; fields in §14.10.3 |

#### 14.10.2 Unlabelled datasets and `Dataset.from_frame`

**`claim_count=None`** (D-175, owner-approved). `Dataset.claim_count:
NDArray[np.int64] | None`. A dataset without counts is *unlabelled*; it
has `claims is None`.

- `len`, `X`, `exposure`, `start_date`, `policy_id` and `predict` of every
  baseline work on it.
- `fit` (every baseline, `Oracle` included), `Task.evaluate`,
  `Task.evaluate_severity`, `Task.evaluate_pure_premium`, `Task.ceilings`,
  `coefficient_recovery` and anything else that needs labels raise
  `ValueError("<subject> needs claim counts; this dataset has none (an
  unlabelled part)")`. `<subject>` is the qualified name of the callable:
  `Task.evaluate`, `Task.evaluate_severity`, `Task.evaluate_pure_premium`,
  `Task.ceilings`, `coefficient_recovery`, or `<class name>.fit` (for
  example `PoissonGLM.fit needs claim counts; this dataset has none (an
  unlabelled part)`). The check comes after the type check of the dataset
  and before any other.
- The identity rule of a task (D-037, D-102, D-126) on an unlabelled
  dataset compares `policy_id`, `start_date` and, on a task without
  defects, `exposure`, and skips the count comparison. So `Task.truth(on)`
  and `Oracle(task).predict(on)` work on an unlabelled part of the task;
  `Task.clean_data(on)` returns an unlabelled dataset (`claim_count` and
  `claims` `None`).
- `to_frame()` omits the column `claim_count` (columns `policy_id`, the
  columns of `X`, `exposure`, `start_date` when present).
- `Dataset.__eq__` treats two `None` as equal; `None` against an array is
  unequal.
- Constructor: `claims` given with `claim_count=None` raises
  `ValueError("claims must be None when claim_count is None (an unlabelled
  part has no claims)")`. The positional order is unchanged: `claim_count`
  is still passed, `None` included.
- Pickling revalidates through the constructor, as for a labelled dataset.

**`Dataset.from_frame`**:

```python
@classmethod
def from_frame(cls, frame: pd.DataFrame, *, claims: pd.DataFrame | None = None,
               feature_dag: Mapping[str, Any] | None = None) -> Dataset
```

1. `frame` must be a `pd.DataFrame` (`TypeError("frame must be a pandas
   DataFrame, got <type name>")`); rows are taken by position, the index
   is ignored.
2. `policy_id` and `exposure` are required (`ValueError("the frame has no
   column '<name>'; Dataset.from_frame needs policy_id and exposure")`).
   `claim_count` and `start_date` are optional. Every other column is a
   feature, in frame order. The reserved names of `X` (`lambda_true`,
   `mu_true`, `pp_true`) are refused by the constructor with its message.
3. Without a `claim_count` column the dataset is unlabelled and `claims`
   must be `None` (the constructor's message above).
4. `start_date`: a time-zone-naive `datetime64` column of any unit is
   passed as is; a column of strings is parsed with
   `pd.to_datetime(values, format="%Y-%m-%d")`, and a missing value or
   another form raises `ValueError("start_date must hold dates
   YYYY-MM-DD; row <i> holds <value repr>")`. The constructor's rules
   (whole days, not NaT) then apply.
5. With `feature_dag` (the value of `Card.feature_dag`, or the
   `feature_dag` of a suite `task.json`, §14.6), every column of `X` that
   `feature_dag["features"]` describes is converted by its `dtype`:
   - `"categorical"` and `"ordered categorical"`: `pd.Categorical(values,
     categories=entry["categories"], ordered=(dtype == "ordered
     categorical"))`; a missing value stays missing; a non-missing label
     outside the categories raises `ValueError("column '<c>' has the label
     <label repr>, which is not one of its <k> categories in
     feature_dag")`;
   - `"int64"`: a column of an integer dtype becomes int64; a float column
     stays float64 (the convention of observed data with missing values,
     §13.6) and every non-missing value must be integral
     (`ValueError("column '<c>' is an integer feature in feature_dag but
     holds the non-integral value <value repr>")`); any other dtype raises
     `TypeError("column '<c>' is an integer feature in feature_dag but has
     the dtype <dtype>")`;
   - `"float64"`: cast to float64.
   Columns that `feature_dag` does not describe, and features it describes
   that the frame lacks, are not an error; the former are kept as given.
6. Without `feature_dag` every column is kept as given (the GLM-type
   baselines then refuse string `vehicle_model` and `postcode`, as in 0.4).
7. Property (test, `tests/test_dataset.py`, levels 0-4, `dgp_seed` 0,
   2,000 policies): for `d` in `task.data` and both parts of
   `task.split()`, `Dataset.from_frame(d.to_frame(), claims=d.claims,
   feature_dag=task.card().feature_dag) == d`, directly, through Parquet
   (skipped without pyarrow), and through CSV text read with
   `pd.read_csv(..., float_precision="round_trip", dtype=<the card's
   corruption["missing"]["dtypes"], or None without missing values>)`
   (§13.11: no CSV round-trip promise without that schema).

#### 14.10.3 Members and their verdicts

*Stable* members are covered by §14.11; *not covered* members exist but
may change in any release. Constructors marked "not covered" belong to
objects that insbench builds; their fields are stable and new fields are
appended at the end.

| Owner | Member | At 1.0 | Verdict |
| --- | --- | --- | --- |
| `Task` | `level`, `n_policies`, `dgp_seed`, `seed` | properties, `int` | stable |
| `Task` | `knobs` | property, a new `dict[str, Any]` per access | stable |
| `Task` | `data` | property, a new `Dataset` per access | stable |
| `Task` | `split` | `(kind: str = "random", test_size: float = 0.2) -> tuple[Dataset, Dataset]` | stable |
| `Task` | `evaluate` | `(pred_rate: ArrayLike, /, *, on: Dataset) -> Report` | stable; the prediction is positional-only (changed) |
| `Task` | `evaluate_severity` | `(pred_severity: ArrayLike, /, *, on: Dataset) -> Report` | stable (changed) |
| `Task` | `evaluate_pure_premium` | `(pred_premium: ArrayLike, /, *, on: Dataset, power: float = 1.5) -> Report` | stable (changed) |
| `Task` | `ceilings` | `(*, on: Dataset) -> Ceilings` | stable, unchanged (keyword-only) |
| `Task` | `truth`, `clean_data` | `(on: Dataset) -> pd.DataFrame`, `(on: Dataset) -> Dataset` | stable |
| `Task` | `card` | `() -> Card` | stable |
| `Task` | equality and hashing | identity; hashable | stable |
| `Task` | constructor, `__repr__` (prints `seed=<keyed>` for a keyed seed, §14.5), pickles across versions | | not covered |
| `Dataset` | the six fields | annotations of §14.10.1 | stable |
| `Dataset` | `from_frame` | §14.10.2 | stable (new) |
| `Dataset` | `to_frame() -> pd.DataFrame`, `__len__`, `__eq__` (value; not hashable) | | stable |
| `Dataset` | `__repr__`, pickles across versions | | not covered |
| `Report` | fields `score, excess, best_constant_excess, best_constant, observed_deviance, oracle_observed_deviance, gini, oracle_gini, gini_ratio, calibration, n_policies, n_claims, total_exposure, target, power`; `to_dict() -> dict[str, Any]` (keys = field names, NaN as `None`); value equality, not hashable | | stable |
| `Report` | constructor, `__str__` (the table), `__repr__` | | not covered |
| `Calibration` | fields `overall: float, by_decile: tuple[float, ...], exposure_share: tuple[float, ...], max_abs_log_ratio: float`; `to_dict()` | | stable |
| `Ceilings` | fields `linear, additive, best_constant_excess, linear_excess, additive_excess, n_policies`; `to_dict()` | | stable; `__repr__` not covered |
| `Card` | the 14 fields; `linear_coefficients`, `severity_linear_coefficients` (properties, `dict[str, float]`); `to_dict()`; `to_json(*, indent: int \| None = 2) -> str`; `from_dict(data: Mapping[str, Any]) -> Card`; `from_json(text: str \| bytes) -> Card`; value equality | | stable |
| `Card` | class attributes `schema_version` (5), `data_license`, `disclaimer` | | stable: the public path to these values |
| `Card` | constructor, `__str__`, `__repr__`, the bytes of `to_json()` | | not covered |
| `Model`, `FrequencyModel` | `fit`, `predict` | §14.10.1 | stable |
| `Null` | `constant -> float`, `target -> str` | properties | stable |
| `Null` | `rate` | | removed (use `constant`) |
| `Oracle` | `target -> str` | property | stable |
| `PoissonGLM`, `PoissonGAM`, `GammaGLM` | `params -> pd.Series` (coefficients), `covariance -> pd.DataFrame`, `std_errors -> pd.Series`, `converged -> bool`, `n_iter -> int`, `columns -> tuple[str, ...]` | properties | stable |
| `PoissonGAM` | `knots -> dict[str, tuple[float, ...]]` | property | stable |
| `PoissonGAM` | `n_knots` | instance attribute | not covered (the constructor argument is stable) |
| `PoissonGLMM` | `params`, `columns`, `converged`, `n_iter` (as above); `random_effects -> dict[str, pd.Series]`; `variance_components -> dict[str, float]` | properties | stable |
| `PoissonGLMM` | `n_outer -> int`, `spatial -> bool` | properties | not covered (the constructor argument `spatial` is stable) |
| `LightGBMPoisson`, `LightGBMTweedie` | `hyperparameters -> dict[str, Any]` | read-only property returning a copy (replaces the mutable instance attribute `params`) | stable (new) |
| `LightGBMPoisson`, `LightGBMTweedie` | `feature_names -> tuple[str, ...]` | property | stable |
| `LightGBMPoisson`, `LightGBMTweedie` | `booster -> Any` | property; the object belongs to lightgbm | not covered |
| `CoefficientRecovery` | fields `table: pd.DataFrame, share_within_2se: float, wald: float, df: int, p_value: float, target: str`; identity equality | | stable; constructor and `__str__` not covered |
| internal modules | `insbench.card.SCHEMA_VERSION`, `DATA_LICENSE`, `DISCLAIMER`; `insbench.baselines.lgbm.DEFAULT_PARAMS`, `TWEEDIE_VARIANCE_POWER`; `insbench.baselines.gam.DEFAULT_N_KNOTS`; `insbench.config.check_copy_ids`; the other functions of `insbench.metrics` | | not covered; public paths: `Card.schema_version`, `Card.data_license`, `Card.disclaimer`, `LightGBMPoisson().hyperparameters`, the default `n_knots=6` |
| command line | `insbench generate` with `--out --level --n-policies --dgp-seed --seed --set --format --overwrite`; `insbench levels`; `--version`; `python -m insbench`; exit status 0, 1, 2, 130; `allow_abbrev=False`; output file names, column names and order, the CSV conventions (D-081) and the Parquet column types | | stable (D-070, D-081, D-152) |
| command line | stdout text, help text, the summary line, Parquet bytes | | not covered |

The docstring of `LightGBMPoisson` and `LightGBMTweedie` cites
`LightGBMPoisson().hyperparameters`, not `DEFAULT_PARAMS`.

#### 14.10.4 Provisional names and internal modules

`insbench.suite` is provisional as a whole (D-175): it may change in a
minor release, and each change is listed in the changelog. Its `__all__`
has 11 names, in the order below; the signatures are those of the
defining sections, which are normative (this table abbreviates them).

| Name | Kind | Signature | Defined in |
| --- | --- | --- | --- |
| `list_suites` | function | `() -> tuple[str, ...]` | §14.4 |
| `get_suite` | function | `(name: str = "suite-2027.1") -> SuiteDefinition` | §14.4 |
| `TaskSpec` | frozen dataclass | one task of a suite definition | §14.4 |
| `SuiteDefinition` | frozen dataclass | `suite`, `practice`, ..., `cells`, `tasks`; `task(label: str) -> TaskSpec`; `select(*, cell: str \| None = None, visibility: str \| None = None) -> tuple[TaskSpec, ...]` | §14.4 |
| `open_task` | function | `(task: str, *, suite: str = "suite-2027.1") -> Task` | §14.4 |
| `load_part` | function | `(root: str \| os.PathLike[str], task: str, part: str) -> Dataset`; the test part of a hidden task is unlabelled (§14.10.2) | §14.6 |
| `verify` | function | `(root: str \| os.PathLike[str] \| None = None, *, suite: str = "suite-2027.1", tasks: Iterable[str] \| None = None, mode: str = "files", manifest: str \| os.PathLike[str] \| None = None) -> list[str]` | §14.6 |
| `write_predictions` | function | `(directory, task: str \| TaskSpec, target: str, *, policy_id, prediction, suite="suite-2027.1", suite_dir=None) -> pathlib.Path` | §14.7 |
| `finalize_submission` | function | `(directory, *, suite, submission_id, method, authors, track, declarations, licence, description="", team=None, code_url=None, paper_url=None, suite_dir=None) -> pathlib.Path` | §14.7 |
| `read_submission` | function | `(source, manifest: Manifest, *, allow_reference: bool = False, directory_name: str \| None = None) -> Submission` | §14.7 |
| `score_submission` | function | `(submission: Submission, manifest: Manifest, truth: TruthSource, *, part: Literal["hidden", "open"], rules: Rules = Rules()) -> dict[str, dict[str, CellScore]]` (target → cell label → `CellScore`) | §14.8 |

Types that appear in these signatures (`Manifest`, `TruthSource` and its
`TruthTable`, `Submission`, `SubmissionError`, `Problem`, `Rules`,
`CellScore`, `SuiteMismatch`) are imported by `insbench/suite/__init__.py`
(package CLI, which owns its final exports), so that a caller reaches them
as `insbench.suite.<name>` and never through an internal underscore
module; they are provisional with the namespace and are not in
`insbench.suite.__all__`. `KeyedSeed` and everything that touches a key
stay internal.

The command `insbench suite` and every sub-command under it (`list`,
`build`, `verify`, `fetch`, `keygen`, `truth`, `reveal`, `pack`,
`finalize`, `check-submission`, `score`; options in §14.6-§14.8) are
provisional; the help text of each starts with `Provisional (spec §14):`
(§14.6). The commands `generate` and `levels` stay stable.

**Internal, by declaration** (D-175, owner-approved): every module other
than `insbench` and `insbench.baselines` is internal, whether or not its
name starts with an underscore: `insbench.card`, `insbench.config`,
`insbench.metrics`, `insbench.task`, `insbench.cli`, `insbench.rng`, the
other modules of the package, `insbench.components`, the submodules
`insbench.baselines.gam`, `.gamma`, `.glm`, `.glmm`, `.lgbm`, `.null`,
`.oracle`, `.recovery` and the `_`-modules of `insbench.baselines`, the
underscore modules of `insbench` and of `insbench.suite`. No module is
renamed. The declaration is written in the package docstring of
`insbench/__init__.py` (which lists the 14 names and `insbench.baselines`),
in `docs/stability.md` (§14.11.6) and in the overview's "Public API"
block. Public docstrings and the user pages of the site do not point into
internal modules; doctests may import them (D-180, `tests/test_docs.py`).
The allow-list of `tests/test_package.py:25-43` gains the sub-package
`suite` (underscore modules are outside its check).

#### 14.10.5 The API snapshot

`tests/test_public_api.py` builds a snapshot of the public surface by
introspection and compares it with `tests/api/public_api.json`. The file
is JSON written with `json.dumps(snapshot, indent=1, sort_keys=True) +
"\n"`:

```json
{"format": 1,
 "names": {"insbench": ["Calibration", "..."], "insbench.baselines": ["..."],
           "insbench.suite": ["..."]},
 "callables": {"insbench.make_task": {"parameters": [["level", "POSITIONAL_OR_KEYWORD", "0", "int"], "..."],
                                      "return": "Task"},
               "insbench.Task.evaluate": {"parameters": [["pred_rate", "POSITIONAL_ONLY", null, "npt.ArrayLike"],
                                                         ["on", "KEYWORD_ONLY", null, "Dataset"]],
                                          "return": "metrics.Report"}},
 "classes": {"insbench.Dataset": {"bases": ["object"], "equality": "value", "hashable": false,
                                  "fields": [["policy_id", "NDArray[np.int64]"], "..."],
                                  "members": {"from_frame": "classmethod", "to_frame": "method"}}},
 "card": {"schema_version": 5, "min_readable_schema": 4,
          "keys": ["schema_version", "..."], "knobs": ["target_freq", "...", "world_structure"]},
 "cli": {"stable": {"generate": ["--dgp-seed", "..."], "levels": []},
         "provisional": {"suite": {"build": ["..."], "...": ["..."]}},
         "exit_codes": [0, 1, 2, 130]}}
```

- `callables` holds every public function and every public method of a
  public class, keyed by its public path (`insbench.Calibration`, not
  `insbench.metrics.Calibration`). A parameter is `[name, kind,
  repr(default) or null, annotation or null]`; `kind` is the name of
  `inspect.Parameter.kind`; `self` and `cls` are omitted.
- An *annotation* is the source text of the annotation node
  (`ast.unparse` of the node in the `def`, the dataclass field or the
  property getter), for example `"NDArray[np.int64] | None"` or
  `"npt.ArrayLike"`, as spelled in the module. Source text does not depend
  on the Python or numpy version, so the snapshot is equal in every CI
  cell; a re-spelling of the same type (an import alias) is a snapshot
  change and, after 1.0.0, needs an entry in `ALLOWED_ANNOTATION_CHANGES`.
- `classes` records the bases, `equality` (`"value"` or `"identity"`),
  `hashable`, the dataclass fields with their annotations, and every
  public member with its kind (`method`, `classmethod`, `staticmethod`,
  `property`, `class attribute`, `instance attribute`).
- `card` records `SCHEMA_VERSION`, `MIN_READABLE_SCHEMA`, the keys of
  `Card.to_dict()` in order and `KNOB_NAMES`.
- `cli` records the options of every command, sorted.
- `python -m tests.test_public_api --write` rewrites the file. A diff of it
  needs a CHANGELOG entry (CONTRIBUTING).

Tests (`tests/test_public_api.py`, fast suite):

| Test | Asserts |
| --- | --- |
| `test_public_api_matches_the_snapshot` | the introspected surface equals `tests/api/public_api.json` |
| `test_public_api_is_compatible_with_1_0_0` | against `tests/api/public_api_1.0.0.json`: every name, class member, field, card key, knob, stable command, option and exit code of 1.0.0 exists; every 1.0.0 parameter exists in the same positional order with the same default and a kind that accepts every call the old kind accepted (`POSITIONAL_ONLY` or `KEYWORD_ONLY` may become `POSITIONAL_OR_KEYWORD`, never the reverse); a new parameter has a default; an annotation differs from 1.0.0 only if the pair (path, parameter) is listed in `ALLOWED_ANNOTATION_CHANGES` of the test with the changelog line that announces it. `insbench.suite` and `cli.provisional` are exempt. Skipped, with the reason "written by the release pull request", until the file exists; never skipped afterwards |
| `test_compatibility_rule_detects_each_kind_of_break` | on synthetic snapshots, each of {name removed, parameter removed, default changed, kind narrowed, positional order changed, new parameter without default, field removed, card key removed, knob removed, option removed, exit code removed, annotation changed and not listed} is reported, and none of {name added, parameter with default added, kind widened, field appended, knob appended} is |

`tests/api/public_api_1.0.0.json` is a copy of `public_api.json` written
by the release pull request "Release 1.0.0" and never edited afterwards;
its SHA-256 is the constant `PUBLIC_API_1_0_0_SHA256` of
`tools/release_check.py`, checked in the fast suite
(`tests/test_release_files.py`) and by `release_check source` (§14.13.6).

#### 14.10.6 Card schema 5

Decision: D-178. One package (CARD5), one commit. In `insbench/card.py`:

```python
SCHEMA_VERSION: Final[int] = 5
MIN_READABLE_SCHEMA: Final[int] = 4
_UPGRADERS: Final[Mapping[int, Callable[[dict[str, Any]], dict[str, Any]]]] = {4: _upgrade_4_to_5}
```

- **Content.** Schema 5 adds exactly one thing: the knob `world_structure`
  (§14.2) in `knobs`, the 30th and last key in `KNOB_NAMES` order, and its
  copy in `world["knobs"]` (checked equal by `__post_init__`, §13.11). No
  top-level key is added: `Card` keeps its 14 fields, and there is no
  `sample_streams` key (a hidden task never has a card; its sample-stream
  scheme is recorded in `task.json`, §14.6). Under `"narrow"`,
  `World.to_dict()` has exactly the keys of 0.4; the entries that a wide
  world adds inside `world` are those of §14.2 (nested keys of `world`
  are not part of the strict key check, §13.11).
- **Reading.** `Card.from_dict` (and `from_json` through it) reads
  `schema_version` first (`_count`, as today), then: a version above
  `SCHEMA_VERSION` or below `MIN_READABLE_SCHEMA` is refused with the
  messages below; a version from `MIN_READABLE_SCHEMA` to
  `SCHEMA_VERSION - 1` is upgraded by applying `_UPGRADERS[v]` until it is
  `SCHEMA_VERSION`; the result is validated exactly as a schema-5 card
  (strict top-level keys, strict knob set, world consistent with `knobs`
  and `dgp_seed`). The strict knob set is checked by the constructor after
  the world checks: `ValueError("knobs must be the 30 knobs of
  schema_version 5 (missing: ...; unexpected: ...)")`, names as a set (D-209).
  The constructor accepts only `SCHEMA_VERSION`.
- **`_upgrade_4_to_5(data)`**, a pure function: a deep copy of `data` in
  which `knobs["world_structure"] = "narrow"` is appended, the same is
  appended to `world["knobs"]` when `world` is a mapping with a mapping
  `knobs` that lacks it (one that holds it is left alone, so that a
  contradiction is reported by the world check, not repaired; D-209), and
  `schema_version` is 5. Nothing else changes, in particular
  not `insbench_version`, `numpy_version` or a seed. A schema-4 mapping
  whose `knobs` already holds `world_structure` raises
  `ValueError("the card has schema_version 4 but its knobs hold
  world_structure, a knob of schema_version 5")`. Contract of every
  upgrader $n \to n+1$: it adds exactly the values that the newer writer
  produces for the same task and changes nothing else; a change that
  cannot be upgraded this way is a major change (§14.11.2).
- **Messages** (`_OLD_LAYOUTS` unchanged for 1, 2 and 3), with
  `<lo>` = `MIN_READABLE_SCHEMA` and `<hi>` = `SCHEMA_VERSION`:
  - older than readable: `the card has schema_version <v>; this version of
    insbench reads schema_version <lo> to <hi>. Version <v> is <layout>;
    regenerate the card with this version of insbench: make_task with the
    card's level, n_policies, dgp_seed, seed and knobs, then Task.card()`;
  - newer: `the card has schema_version <v>; this version of insbench
    reads schema_version <lo> to <hi>: the card was written by a newer
    insbench`;
  - the constructor with a readable older version: `the card has
    schema_version <v>; construct it with Card.from_dict or
    Card.from_json, which upgrade it to schema_version <hi>`.
- **Seeds.** `Card.__post_init__` raises `TypeError("<name> must be an int,
  got <type name>")` for `dgp_seed`, then `seed`, unless `type(value) is
  int`: a `bool`, a numpy integer and every `int` subclass are refused
  (`seed must be an int, got KeyedSeed` for a keyed seed, §14.5, without
  importing it). The range check of `check_seed` follows. So
  `Task.card()` of a task with a keyed seed raises, and no card of a
  hidden task can be written. JSON integers are `int`, so every card read
  from JSON passes.
- **Fixtures.** `tests/golden/cards_schema4/schema4_l{0,1,2,3,4}_d0.json`:
  `make_task(level, n_policies=2_000, dgp_seed=0, seed=0).card().to_json()
  + "\n"`, written by the code of commit 9b877de (the v0.4 state, for
  example from `git archive 9b877de` in a scratch directory) before any
  file of this stage changes `KNOB_NAMES`, and never rewritten.
- **Tests** (`tests/test_card.py`): each fixture, read with
  `Card.from_json`, equals the card that the current code writes for the
  same call once the two version strings are copied from the fixture,
  compared by the JSON digest of `insbench/_digest.py` (skeleton SHA-256
  and float digest at rtol 1e-10, §14.6), so the test holds on every
  platform; JSON round trip of a schema-5 card at levels 0-4; schemas 1-3
  and `SCHEMA_VERSION + 1` refused with the messages above, through
  `from_dict`, `from_json` and the constructor; a schema-4 mapping refused
  by the constructor; a seed of type `bool`, `numpy.int64` and an `int`
  subclass refused; a synthetic upgrader registered by the test is applied
  exactly once.
- **Pins that change in the same commit:** `tests/test_config.py:250-252`
  (29 → 30 knobs, the slices of `KNOB_NAMES`), `tests/test_card.py:101-106`
  (`SCHEMA_VERSION == 5`, the JSON prefix, `"card schema version 5"`, 30
  knobs), `tests/test_card.py:401-418` (the three refusal texts, and the
  newer schema becomes 6), `:507-510` and `:927-931` (the message
  patterns), `:602-603`, `tests/test_level3.py:146, 149`,
  `tests/test_api.py:98`, the docstring of `SCHEMA_VERSION`
  (`insbench/card.py:31-45`, gains "Version 5 (insbench 1.0, spec §14.10)
  adds the knob `world_structure`: 30 knobs") and the `schema_version`
  default in the `Card` docstring; §13.11's "the 29 knobs" (its
  items `knobs` and `world`) reads 30 from schema 5. The knob enters `KNOB_NAMES` in the
  same commit as schema 5, so no commit writes a schema-4 card with 30
  knobs.
- **No-go** (D-174). If the knob is removed before rc1, schema 5 goes with
  it: `SCHEMA_VERSION` stays 4, `MIN_READABLE_SCHEMA` is 4, `_UPGRADERS` is
  empty and the chain is tested with the synthetic upgrader only; the seed
  rule stays.

#### 14.10.7 Changes against 0.4

All approved by the owner on 2026-12-17 (D-175). Nothing was ever
released, so none of them has a deprecation cycle (§14.11.5). The
CHANGELOG lists them under the stage's section:

**Added**

- `insbench.evaluate`, `insbench.evaluate_severity`,
  `insbench.evaluate_pure_premium`: task-free scorers; the prediction is
  positional-only, the truth, the exposure and the claim data are required
  keywords.
- `insbench.Calibration`, `insbench.WorldError` (re-exports) and
  `insbench.ReproducibilityWarning` (new; `make_task` warns on a numpy
  outside `VERIFIED_NUMPY`, §14.11.4).
- `Dataset.from_frame(frame, *, claims=None, feature_dag=None)`.
- The knob `world_structure` (`"narrow"` default, `"wide"`, §14.2), its
  `list_levels()` column, card schema 5; `Card.from_dict` and
  `Card.from_json` read cards of schema 4 and upgrade them.
- The provisional package `insbench.suite` and the provisional command
  `insbench suite`.
- `LightGBMPoisson.hyperparameters`, `LightGBMTweedie.hyperparameters`.
- `docs/stability.md`: the stability contract.

**Changed**

- `Dataset.claim_count` is `NDArray[np.int64] | None`; an unlabelled
  dataset has no claims, predicts, and refuses `fit`, `Task.evaluate*`,
  `Task.ceilings` and `coefficient_recovery` (§14.10.2).
- `Task.evaluate`, `Task.evaluate_severity`, `Task.evaluate_pure_premium`:
  the prediction is positional-only; `pred_rate=`, `pred_severity=` and
  `pred_premium=` by keyword raise `TypeError`.
- `LightGBMPoisson(**hyperparameters)`, `LightGBMTweedie(**hyperparameters)`:
  the attribute `params` (a mutable `dict`) is replaced by the read-only
  property `hyperparameters`, which returns a copy.
- Card schema 5; `Card` refuses a seed whose type is not exactly `int`
  (numpy integers were accepted).
- `Task.__repr__` prints `seed=<keyed>` for a keyed sample seed (§14.5).
- Every module other than `insbench` and `insbench.baselines` is declared
  internal.

**Removed**

- `Null.rate` (use `Null.constant`).

**Data changes**

- None: every value of levels 0-4 equals that of `0.4.0.dev0` (D-177,
  `tests/golden/frozen_major_1.json`).

### 14.11 Versioning

Decisions: D-176 (the contract), D-157 (the version line, §14.1), D-150
(pickles), D-177 (data freeze). The normative wording is
`docs/stability.md`; this section fixes its content and the mechanisms
behind it.

#### 14.11.1 Version strings

- `insbench.__version__` is a PEP 440 literal in `insbench/__init__.py`
  (hatch reads it); no version is derived from git tags. The line is that
  of §14.1: `1.0.0.dev0` (first commit of the stage), `1.0.0rc1` (last),
  `1.0.0rc2`, ... (fix rounds after real CI runs), `1.0.0` (release pull
  request), `1.0.1.dev0` (first commit after the tag). No rc is tagged
  (§14.13.4).
- Shape test (`tests/test_api.py`, replaces the literal of line 43):
  `re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?",
  insbench.__version__)`. Equality with the installed metadata stays in
  `tests/test_package.py`.
- Classifier: `Development Status :: 4 - Beta` for every version with
  `.dev`, `a`, `b` or `rc`; `Development Status :: 5 - Production/Stable`
  for a final version.
- `CITATION.cff` `version` equals `__version__`. `tests/test_release_files.py`
  checks that `__version__`, `CITATION.cff`, the classifier and the first
  CHANGELOG section agree.
- `insbench_version` in a card is the version of the writer: provenance,
  never checked on load, kept by an upgrade (§14.10.6).

#### 14.11.2 SemVer and the data clause

insbench follows Semantic Versioning 2.0.0 from 1.0.0, for the public API
of §14.10.

| Release | May |
| --- | --- |
| PATCH | fix bugs without changing the public API or generated data; admit a numpy feature release to `VERIFIED_NUMPY` after verification (§14.11.4); change documentation |
| MINOR | add public names; add optional parameters whose defaults keep earlier behaviour; add knobs whose defaults leave every earlier output bit-identical; add levels, commands and options; append fields to result objects and keys to `to_dict()`; add a card schema with an upgrader; deprecate (§14.11.5); change a baseline's defaults (CHANGELOG heading "Baseline results"); drop an end-of-life Python or raise a dependency lower bound that is at least 24 months *(prov.)* old; change anything provisional |
| MAJOR | remove or change incompatibly anything stable; change generated data for any input that an earlier release of the same major accepted |

**Data clause.** For every call `make_task(level, n_policies=...,
dgp_seed=..., seed=..., overrides=...)` that release 1.a accepts, every
later release 1.b returns the same data in a verified environment:
`Task.data`, `Task.clean_data(on)`, `Task.truth(on)`, both parts of
`Task.split(kind, test_size)`, the claims tables, and
`postcode_table(n)`; integer, boolean, categorical, string and date
columns bit for bit, floating-point columns within a relative tolerance
of 1e-10. The files of `insbench generate` hold these tables; their bytes
are equal only where the floats are bit-equal. Metric definitions do not
change within a major. The clause covers seeds of type `int` (and numpy
integers, which `check_seed` converts to `int`); a keyed seed (§14.5, internal) is outside the Python
API, and the data of hidden suite tasks are fixed by the suite axis (the
published files and the manifest, §14.6).

- **Verified environment:** CPython 3.11 to 3.14 on x86-64 Linux, x86-64
  Windows or arm64 macOS, with a numpy feature release in
  `VERIFIED_NUMPY`. The tolerance is established for these environments by
  the golden snapshots (gate G2, §14.13.3), not proven for every world:
  worlds with a condition number above `MAX_CONDITION` $= 10^4$ are
  refused with `WorldError`, and the tolerance holds for every admissible
  world only up to a condition number of about $10^3$ (§14.12.7, D-177).
- The warning of §14.11.4 is keyed on numpy only: on another platform (for
  example Linux arm64 or macOS x86-64) nothing warns, and the clause does
  not apply.
- **Errata.** A generator bug whose fix would change data is not fixed
  within a major. It is listed under the heading "Errata" of
  `docs/limitations.md`; a fix may be offered through a knob that is off by
  default; a fix on the default path is 2.0.0 and starts a new suite.
- **Not data:** the bytes of a card (they hold version strings; floats of
  `calibration["achieved"]` may differ in the last digits across numpy
  versions), and the numerical results of the baseline models (they depend
  on statsmodels, patsy, lightgbm and the linear-algebra library).

#### 14.11.3 Four version axes

| Axis | Identifier | Changes when |
| --- | --- | --- |
| Package | `MAJOR.MINOR.PATCH` (`insbench.__version__`) | §14.11.2 |
| Card schema | integer `schema_version` (`Card.schema_version`; 5 at 1.0.0) | a knob is added, or a key of the card changes meaning or goes away; every 1.y reads every card written by a 1.x with x ≤ y, from schema 4 on (§14.10.6) |
| Suite | `suite-YYYY.N` (`suite-2027.1`) | a new set of tasks is cut; a published suite never changes, and an error is corrected by a new suite (§14.4) |
| Leaderboard rules | rule version (`2027.1-r1`), recorded in every result; the submission format has its own integer `schema` (1) | the scoring rule, a limit or the submission format changes (§14.8) |

Every 1.x release regenerates the open tasks of every suite published
under major 1 ("Suite (open)", §14.9); Scores are comparable within one
suite and one rule version only.

#### 14.11.4 Verified numpy releases and `ReproducibilityWarning`

The requirement stays `numpy>=2.1,<3`. In `insbench/_numpy.py`:

```python
VERIFIED_NUMPY: Final[tuple[tuple[int, int], ...]]


class ReproducibilityWarning(UserWarning): ...


def check_numpy() -> None: ...
```

- `VERIFIED_NUMPY` lists (major, minor) pairs in ascending order. At
  `1.0.0rc1` it lists only the pairs whose golden tests passed in the
  local checks L1 and L2 and in the reference environment (macOS arm64,
  numpy 2.5.3, §14.13.5), and `docs/stability.md` labels the list "macOS
  arm64 only, CI pending". The list becomes final in the release pull
  request, after gate G2: a pair enters only when `golden` (both ends) or
  `golden-numpy` (the middle) passed on it on the three systems; the label
  is then removed.
- `check_numpy()` reads `numpy.__version__` and nothing else, takes the
  first two integer components with `re.match(r"(\d+)\.(\d+)", version)`
  (`2.6.0.dev0` and `2.6.0rc1` give `(2, 6)`), and, when the pair is not in
  `VERIFIED_NUMPY` (or the version does not parse), calls
  `warnings.warn(ReproducibilityWarning(message), stacklevel=3)` once per
  process: a module flag `_warned` is set after the first warning and is
  never reset (tests patch it). `make_task` calls it once, before any draw.
- Message, exactly: `numpy <X.Y.Z> is not a verified numpy version for
  insbench <insbench version> (verified: <list>); generated data may differ
  from the reference data, see docs/stability.md`, with `<X.Y.Z>` =
  `numpy.__version__` and `<list>` the pairs written `2.1, 2.2, ...`.
- pytest filter (`pyproject.toml`), by message with a builtin category,
  never by an insbench class (importing the class while pytest reads its
  configuration would cost the coverage of every module-level line):
  `"default:numpy .* is not a verified numpy:UserWarning"`.
  `tests/test_hygiene.py` asserts that no `filterwarnings` entry names a
  category inside `insbench`.
- Tests (`tests/test_reproducibility.py`): `test_running_numpy_is_verified`
  fails with "numpy X.Y passes the golden tests here: add (X, Y) to
  VERIFIED_NUMPY and to docs/stability.md in a patch release" when the
  running pair is unlisted (the weekly job `prerelease` is the early
  warning); `test_unverified_numpy_warns_once` (with `numpy.__version__`
  patched to `9.9.0` and `_warned` reset, two `make_task` calls emit
  exactly one `ReproducibilityWarning` whose message matches the filter
  pattern, and the data equal those without the patch);
  `test_verified_list_matches_the_docs` (the pairs equal the line
  `Verified numpy releases: <list>.` of `docs/stability.md`, which at rc1
  reads `Verified numpy releases: <list> (macOS arm64 only, CI pending).`).
- Admission of a numpy minor after 1.0.0: the jobs `golden` and
  `golden-numpy` and "Suite (open)" pass on it on the three systems; one
  commit adds the pair to `VERIFIED_NUMPY`, the line of
  `docs/stability.md` and a CHANGELOG line; a patch release follows.

#### 14.11.5 Deprecation

A stable name, parameter, option, knob or card key is removed only in a
major release, after it has been deprecated for at least two minor
releases and at least six months *(prov.)*. A deprecated item keeps
working and emits `FutureWarning`. Result-object fields are never removed
in major 1; a superseded field stays and is documented as superseded.
Provisional names change without a deprecation cycle. At 1.0.0 nothing is
deprecated (nothing was released before).

`insbench/_deprecation.py` (internal):

```python
F = TypeVar("F", bound=Callable[..., Any])

class Deprecation(NamedTuple):
    name: str          # qualified public name, for example "insbench.Task.evaluate"
    since: str         # "1.y"
    removal: str       # "2.0"
    instead: str       # the replacement, as text

REGISTRY: list[Deprecation]

def deprecated(*, since: str, removal: str, instead: str) -> Callable[[F], F]
    # a function, method or property getter; warns FutureWarning with stacklevel=2
def renamed_parameter(old: str, new: str, *, since: str, removal: str) -> Callable[[F], F]
    # accepts old= by keyword, forwards it to new, warns; both given -> TypeError
def module_getattr(module: str, moved: Mapping[str, tuple[str, str, str]]) -> Callable[[str], Any]
    # PEP 562 __getattr__ for a public module: name -> (replacement path, since, removal)
```

- Each helper appends its entry to `REGISTRY` when it decorates.
- Text, one form: ``insbench: `<name>` is deprecated since <since> and
  will be removed in <removal>; use `<instead>`.``
- `tests/test_deprecation.py`: for every `REGISTRY` entry the item warns
  with that text and still works, it is listed under "Deprecated" in
  `CHANGELOG.md` and in the deprecation table of `docs/stability.md`, and
  `removal` has a larger major than `since`; the three helpers on local
  dummy objects (category, text, `stacklevel` pointing at the caller, both
  parameter names given is `TypeError`). The suite turns warnings into
  errors, so insbench cannot use its own deprecated names.

#### 14.11.6 Outside the contract

- every module other than `insbench` and `insbench.baselines`, and every
  name that starts with an underscore (§14.10.4);
- the provisional `insbench.suite` and `insbench suite` (the file formats
  of a published suite are fixed by the suite axis, not by this list);
- the constructors of `Task`, `Report`, `Calibration`, `Ceilings`, `Card`
  and `CoefficientRecovery`;
- printed text: exception and warning messages, `repr` and `str` of every
  object, the `Report` table, command-line help and stdout (exception and
  warning *classes* are covered; a later release may raise a subclass);
- pickles across insbench versions, or across pandas major versions
  (D-150); a pickle is supported within one environment only;
- running time and memory use;
- the numerical results of baseline models, and the `booster` object;
- the bytes of card JSON, and CSV and Parquet bytes across platforms;
- `tests/`, `benchmarks/`, `leaderboard/` and `tools/` of the repository.

#### 14.11.7 `docs/stability.md`

The page is the normative wording of this contract; DOCS writes it with
this outline, in this order:

| Section | Content |
| --- | --- |
| Stability and versioning | SemVer 2.0.0 from 1.0.0, PEP 440; the public API is declared on this page; everything else is internal even if importable |
| Four version numbers | the table of §14.11.3 |
| What a release may change | PATCH, MINOR, MAJOR as in §14.11.2 |
| Python API | stable: `insbench.__all__`, `insbench.baselines.__all__`; provisional: `insbench.suite`; covered: names, parameter names, order, kinds, defaults and type annotations, documented return values, the fields and `to_dict()` keys of the result objects, the fields and constructor of `Dataset`, exception classes of "Raises" sections, warning categories |
| Generated data | the data clause; the verified environment; the line `Verified numpy releases: ...` (§14.11.4); the warning and the sentence that it is keyed on numpy only; the tolerance is established by the golden snapshots for the verified environments; errata; what is not data |
| World cards | every 1.y reads a card of schema 4 or later written by 1.x; the upgrade is lossless except for the two version strings, which keep their values; a newer schema is refused; seeds are integers below 2**128 and of type `int`; JSON readers that store numbers as doubles lose them |
| Command line and files | the stable items of §14.10.3; `insbench suite` is provisional |
| Suites and the leaderboard | a published suite is immutable; every 1.x regenerates the open tasks of the suites of major 1; Scores compare within one suite and one rule version |
| Baseline models | API covered, numbers not; published results name the versions that produced them |
| Deprecation | the rule of §14.11.5 and the table of current deprecations (empty at 1.0.0) |
| Supported environments | a minor may drop an end-of-life Python and raise a lower bound at least 24 months *(prov.)* old; patches never do; security and integrity fixes on the latest minor only |
| Not covered | the list of §14.11.6 |

### 14.12 Open items at the freeze

Decisions: D-177 (owner-approved: the data freeze and the status of every
open item), D-179 (owner-approved: D-071), D-175 (owner-approved: the
public interface), D-176, D-178, D-180, D-181, and D-185 and D-186
(both owner-approved). §11 lists 70 top-level items in stage order: 12 untagged,
6 tagged v0.2, 31 tagged v0.3 and 21 tagged v0.4. From v1.0 §11 is kept as
written, as the record of its stages, and the status of each item is the
one given here. Where §1–§13 say that the owner is asked, that a question
is open or that a value is provisional, the status of this section applies.

**Owner answers of 2026-12-17.** The owner chose the recommended option on
each of the eight questions of the stage; the answers are listed at the
head of §14 and cited as O1–O8: O1 the route of widening (D-171 to
D-174), O2 the public interface (D-175), O3 CI (D-185), O4 key custody and
the home of the leaderboard (D-186, D-165), O5 the amendments of owner
text (D-160, D-161), O6 the data freeze (D-177), O7 the leaderboard rules
(D-166 to D-168), O8 D-071 (D-179).

#### 14.12.1 Status values

| Status | Meaning |
| --- | --- |
| answered (D-*n*) | settled by decision D-*n*; the disposition says how |
| frozen by default (O6, D-177) | the behaviour, data or constant of 1.0 stays in every 1.x release; another choice needs a new major version and a new suite (§14.11) |
| deferred to 1.x, additive | not in 1.0; may come in a minor release only as an addition that leaves every output of 1.0 unchanged: a knob off by default, a new value of a knob, a new function, class, field, diagnostic or split kind, or a new test. For a baseline model or `coefficient_recovery` it also covers a change of behaviour or defaults, which the contract allows in a minor release (baseline numbers are results, not data; D-176) |
| post-1.0 track | outside insbench 1.x: a separate later track (D-128) |
| stale (no longer applies) | settled before v1.0; only the text of §11 is behind |
| open | needs an answer before `v1.0.0`; no row has this status |

**Documentation** (D-177, D-180). `docs/limitations.md` carries the
disposition sentence of every row whose status is frozen by default,
deferred to 1.x, additive or post-1.0 track (55 rows of the table below,
and the rows of §14.12.3 with one of these statuses), shortened where the
page needs it; it is the single home of these sentences, and the README,
the API reference and the preprint link to it.
`tests/test_docs.py::test_limitations_page_has_every_sentence` holds one
pair (row of §14.12, key phrase) per such row and asserts that each key
phrase occurs in `docs/limitations.md`. Rows answered by a decision are
documented on the page of that decision (stability, suite, leaderboard,
acceptance).

#### 14.12.2 Status of the items of §11

Row *n* is the *n*-th top-level bullet of §11, in the order of §11.

| # | Item (§11) | Stage | Status | Disposition |
| --- | --- | --- | --- | --- |
| 1 | Calibration of §4, the anchors of §5.3 and the presets; the youth × power prior; the level-1 U | untagged | frozen by default (O6, D-177) | No constant of the generator is estimated from a portfolio except the freMTPL2 aggregates of D-132; the targets of §4, the anchors of §5.3, the level presets, the young-driver × power prior of §5.4 (D-054) and the exaggerated driver-age U of level 1 (D-053) are design choices with the status `frozen, no source` (§14.12.6). |
| 2 | λ not bounded off $R$ | untagged | frozen by default (O6, D-177) | The truth is normalised on the reference sample $R$; outside the region $R$ covers, λ is finite and positive but not bounded by its range on $R$: at level 2 a corner of the feature box reaches 65.1 claims a year against 1.32 on $R$. |
| 3 | No ceiling separates pairwise from three-way structure | untagged | deferred to 1.x, additive | At `interaction_order` 3, which no level preset uses, no computed ceiling separates pairwise from three-way structure; such a ceiling may be added in a minor release. |
| 4 | Score of a nearly constant truth | untagged | answered (D-176) | When λ varies only in its last bits, `best_constant_excess` is of the size of rounding error (about $10^{-33}$) and the Score is meaningless; the contract documents this value as undefined, so a later release may return NaN there. |
| 5 | Tolerance $10^{-9}W$ of the decile rule | untagged | answered (D-175) | The tolerance $10^{-9}W$ is part of the definition of the deciles of `Report.calibration` (§8.3, D-034) and is frozen with it. |
| 6 | λ = 0 and zero exposure | untagged | deferred to 1.x, additive | `evaluate` rejects λ = 0 and zero exposure, which no world of 1.0 produces (the artefacts of §13.5 only enlarge the exposure); a rule for deciles without expected claims comes only with a knob that can produce them. |
| 7 | Score unbounded below; a floor for leaderboards | untagged | answered (D-167) | `Report.score` is not clipped; the rules `2027.1-r1` average $\max(S, 0)$ over the worlds of a cell (§14.8). |
| 8 | `MAX_CONDITION` | untagged | answered (D-177) | `MAX_CONDITION` stays $10^4$ (§14.12.7): a `dgp_seed` that builds a world in 1.0 builds the same world in every 1.x, and one that raises `WorldError` keeps raising it. |
| 9 | Subnormal `frailty_var` | untagged | frozen by default (O6, D-177) | A positive `frailty_var` below the smallest normal float is raised to it, not rejected (§5.5). |
| 10 | `n_noise_features` 200 against the memory budget | untagged | frozen by default (O6, D-177) | The budget of 10 s and 2 GB at 1 000 000 policies holds for the level presets; with `n_noise_features` 200 the sampling of the noise columns alone needs about 1.9 GB there, and about 1.6 GB more when `missing_rate` > 0. |
| 11 | `PoissonGAM` on a few thousand policies | untagged | deferred to 1.x, additive | On a few thousand policies `PoissonGAM` warns in about a third of worlds that the estimate may not exist; fewer knots when there are few claims, and a NaN covariance that makes `coefficient_recovery` refuse such a fit, may come in a minor release. |
| 12 | Python 3.15 in CI | untagged | deferred to 1.x, additive | The verified environments are CPython 3.11–3.14 (D-176, D-181); Python 3.15 enters CI when numpy, scipy and pandas publish wheels for it, and the verified environments only through a release. |
| 13 | D-071: "Severity coefficients" at 200 000 policies | v0.2 | answered (D-179) | Decided on 2026-12-17 (owner-approved), after world 1015 failed at 200 000 policies: the criterion runs on 1 000 000 policies in the worlds 1000–1019 and in the fresh worlds 5000–5019, threshold p ≥ 0.001 unchanged (§10.10). |
| 14 | `target_sev`, the severity anchors; κ and σ as knobs | v0.2 | frozen by default (O6, D-177) | `target_sev` = 2 000 is a unit, not a calibrated mean claim: doubling it doubles every amount, `mu_true` and `pp_true` and leaves every Score unchanged up to rounding; the severity anchors and the body shapes (coefficient of variation 1, D-066) are frozen, and shape knobs κ and σ could come only off by default (D-066). |
| 15 | Aligned frequency and severity relativities | v0.2 | frozen by default (O6, D-177) | Frequency and severity relativities share five of six directions and the shape anchors (D-065): corr(log λ, log `mu_true`) over policies has medians 0.71, 0.73 and 0.54 at levels 0, 1 and 2; there is no target for it (`not calibrated`). |
| 16 | Class ceilings of the frequency only | v0.2 | deferred to 1.x, additive | Class ceilings exist for the frequency only; linear and additive ceilings of the severity and the pure premium may be added in a minor release. |
| 17 | `tail_alpha` ≤ 2 | v0.2 | frozen by default (O6, D-177) | The range of `tail_alpha` stays $(1, 20]$: with `tail_alpha` ≤ 2 the claim amounts have infinite variance, severity Scores are unstable and severity recovery is refused. |
| 18 | `LightGBMTweedie` with the hyperparameters of `LightGBMPoisson` | v0.2 | deferred to 1.x, additive | `LightGBMTweedie` uses the hyperparameters of `LightGBMPoisson` and overfits below about 100 000 policies (median Score −5.25, −3.12 and −10.05 at 10 000 policies at levels 0, 1 and 2); do not use it as a small-sample reference. Hyperparameters of its own may come in a minor release, listed under "Baseline results" in the changelog. |
| 19 | Constants of D-091 without a source | v0.3 | frozen by default (O6, D-177) | The constants of D-091 (the Zipf exponent 1, the Webster allocation and the model count; the copula ρ 0.95, the size tilt 0.5, the Matérn 3/2 family, the nugget 0.1, `spatial_range` 0.15 and `n_postcodes` 2000; the two hc weights; the drift rates, κ and the inflation settings of §12.8 and §12.12) have the status `frozen, no source`. |
| 20 | Policy-weighted centring within the brand | v0.3 | frozen by default (O6, D-177) | The effect of a vehicle model is centred within its brand with policy weights, so the spread of the effects depends on the rank of the model (for B12 at 400 models the sd of $z_\text{vm}$ is about 0.69 for rank 001 and 1.11 for rank 006). |
| 21 | Vehicle model given the brand only; no hc interaction | v0.3 | frozen by default (O6, D-177) | The vehicle model depends on the brand only, and no interaction term involves a vehicle model or a postcode, in the wide family too (D-172 does not widen the high-cardinality components). |
| 22 | Independent hc effects of frequency and severity | v0.3 | frozen by default (O6, D-177) | The hc effects of the frequency and the severity are independent draws (D-108); a correlated severity effect has no source. |
| 23 | L3.1 a foregone conclusion | v0.3 | frozen by default (O6, D-177) | L3.1 certifies learnability only (the flat GLM loses about 0.7 of the Score); L3.2 carries the information (§12.12). The criterion is kept as run (invariant 9). |
| 24 | No ceiling of the hc structure | v0.3 | deferred to 1.x, additive | Level 3 is certified by L3.3 on $R$; a public diagnostic of the hc structure (a ceiling with nested indicators of the hc features, or a field `additive_coarse`) may be added in a minor release. |
| 25 | Wald test with hc columns at weight 0 | v0.3 | deferred to 1.x, additive | On a task with hc columns at weight 0, `coefficient_recovery` includes up to about 2 400 sparse indicator columns with true value 0, and the size of its Wald test there is not measured; a refusal of such tasks may come in a minor release. |
| 26 | `World.lambda_true` does not check nesting | v0.3 | deferred to 1.x, additive | `World` is internal (D-175): `World.lambda_true` gives a λ also to a vehicle model under another brand or a postcode outside the policy's region; a check that raises `ValueError` may be added in any release. |
| 27 | Positive definiteness rests on the nugget | v0.3 | frozen by default (O6, D-177) | The postcode field has a nugget of 0.1; a world whose field fails its positive-definiteness guard raises `WorldError` (§12.5). The periodised Matérn field is not adopted. |
| 28 | Cost of `PoissonGLMM`; the cap of `n_postcodes` | v0.3 | deferred to 1.x, additive | `n_postcodes` is at most 5000 because `PoissonGLMM` costs about $p^3$ per outer iteration and `eigvalsh` of the grid Laplacian takes about 10 s at the cap; a wider range needs block elimination or selected inversion and may come in a minor release. |
| 29 | Runtime of the drift criterion | v0.3 | stale (no longer applies) | Settled by D-124: the drift criterion has the marker `drift`, the option `--rundrift` and a job of its own (§12.12); the job is weekly from v1.0 (D-181). |
| 30 | Cards of schema 2 refused | v0.3 | answered (D-178) | Cards are read from schema 4 on (`MIN_READABLE_SCHEMA` 4, §14.10); schemas 1–3 stay refused. |
| 31 | Thresholds of the drift tuning rule | v0.3 | frozen by default (O6, D-177) | The screen threshold 0.02 and the confirmation at 4 sd of the paired difference are the record of the drift tuning rule (D-091, D-125), in no preset, with the status `frozen, no source`. |
| 32 | κ = −0.12 | v0.3 | frozen by default (O6, D-177) | κ = −0.12 (D-107, D-125) is a stress setting chosen by the tuning rule, not an estimate of a real trend: at `concept_drift` 1 the frequency level falls to about 0.49 of its start over the horizon, and at level 4 (`concept_drift` 0.25) by 0.03 a year in log (D-139). |
| 33 | The noise protocol as a reading of D-090 | v0.3 | answered (D-177) | The noise sd measured on `dgp_seed` 0 with `seed` 1–20 (D-107, also used by the level-4 rule of D-140) is confirmed by the owner's freeze decision of 2026-12-17 (§14.12.4). |
| 34 | "without copulas" against the postcode construction | v0.3 | answered (D-177) | The reading of D-095 is confirmed by the owner's freeze decision of 2026-12-17: the postcode is a fixed conditional distribution in the DAG, defined through a Gaussian latent variable shared with `density`; no copula is fitted to data (§14.12.4). |
| 35 | `LightGBMPoisson` and the encoding of the hc features | v0.3 | frozen by default (O6, D-177) | `LightGBMPoisson` encodes the hc features as integer codes in category order (§12.10), so its ranking at level 3 is a result about that encoding, not about the model class; published results say so. |
| 36 | Stress settings; targets anchored at `ORIGIN` | v0.3 | frozen by default (O6, D-177) | ξ = ζ = 1 are stress settings, not realistic trends; `target_freq`, $s$, `target_sev` and the reference statistics describe the portfolio at `ORIGIN` (the start of the window), not the drifting portfolio. |
| 37 | $s$ and `target_freq` under concept drift | v0.3 | frozen by default (O6, D-177) | Under concept drift $s$ holds exactly on $R$ at $\tau = 0$ and $\tau = T$, and `target_freq` at $\tau = 0$; between them the sd of $\log\lambda$ dips and the $R$-mean has a Jensen term, both stored in the card (§12.8). |
| 38 | Unimodal valley under concept drift | v0.3 | frozen by default (O6, D-177) | The driver-age valley stays unimodal under concept drift empirically, not by construction. |
| 39 | Renewals and cancellations deferred (D-087) | v0.3 | stale (no longer applies) | Superseded by D-128 and rows 50 and 51; the overview's exposure row and D-021 carry the amendments. |
| 40 | 365-day years | v0.3 | frozen by default (O6, D-177) | A year has 365 days and a leap day is a label: a 365-day policy that starts on 2024-01-01 ends on 2024-12-30. |
| 41 | No severity concept drift | v0.3 | deferred to 1.x, additive | Concept drift acts on the frequency only; the severity changes over time through `inflation` alone. Severity concept drift could come only as a new knob off by default (tied to `concept_drift` it would change level 4). |
| 42 | Split by calendar exposure | v0.3 | deferred to 1.x, additive | The out-of-time split is by start date (underwriting cohort); a split by calendar exposure changes the exposure and the dataset identity and could come only as a new split kind. |
| 43 | No baseline uses the date | v0.3 | deferred to 1.x, additive | No baseline uses the date; a time-aware baseline (for example a GLM with a date trend) may be added in a minor release. |
| 44 | Overview sentence on the split stream | v0.3 | stale (no longer applies) | The overview's API rules say that the random split uses the stream `split` and the out-of-time split uses no stream (D-106). |
| 45 | Two regression engines | v0.3 | frozen by default (O6, D-177) | Flat GLMs with `vehicle_model` or `postcode` columns use insbench's sparse Newton engine, the others statsmodels; the two handle rank deficiency and the zero-claim warning differently (D-099), and the Poisson regressions are not moved to one engine. |
| 46 | Leroux prior against a BYM model | v0.3 | deferred to 1.x, additive | `PoissonGLMM` uses a Leroux prior, which cannot represent a smooth field plus a nugget; a BYM-type model may be added in a minor release. |
| 47 | No severity baseline models the hc features | v0.3 | deferred to 1.x, additive | The severity truth has hc components (D-108), but no severity baseline models them (`GammaGLM` ignores the columns); a penalised gamma model may be added in a minor release. |
| 48 | Amount inflated at the exact claim time | v0.3 | frozen by default (O6, D-177) | An amount is inflated at the exact claim time within its day, so it is not a function of the published claim date alone; the difference is below $\iota/365$ in log. |
| 49 | Reference level of a flat hc block | v0.3 | frozen by default (O6, D-177) | The reference level of a flat hc block is chosen among the levels with training claims (§12.10), so it depends on the claims of the training part. |
| 50 | Cancellations, recorded design | v0.4 | deferred to 1.x, additive | Exposure does not depend on the features: mid-term cancellation and feature-dependent inception are not modelled in 1.0. The recorded design of §11 (bit-identical at rate 0) may come in a minor release as a knob off by default, under a name chosen then (D-128). |
| 51 | Renewals, recorded analysis | v0.4 | post-1.0 track | insbench 1.x has one period per policy and no policyholder history; renewals belong to a later experience-rating track (D-128). The analysis of §11, with its note to D-087, is kept as the record. |
| 52 | No ceiling of the observed data | v0.4 | deferred to 1.x, additive | The class ceilings use the clean features and the clean exposure (§13.8); an observed additive ceiling or the missing-data ceiling of §11 may be offered as a diagnostic in a minor release. |
| 53 | Claim-level defects | v0.4 | deferred to 1.x, additive | Defects affect the policy records only; claim amounts, claim dates and the claims table are always clean. Amount and date errors could come as a knob off by default; duplicated claim rows and counts that disagree with the claims table break the `Dataset` contract and need a major version. |
| 54 | Malformed labels | v0.4 | deferred to 1.x, additive | Labels are always valid categories with their published dtypes: malformed labels test string normalisation, which the baselines refuse, and are not generated; a stress form would need a knob of its own. |
| 55 | Gross keying typos | v0.4 | deferred to 1.x, additive | No value leaves its logical range (D-137); gross keying typos could come only with a knob of their own, off by default. |
| 56 | Exposure artefacts only enlarge | v0.4 | deferred to 1.x, additive | The recorded exposure is never below the clean exposure; shrinking forms need a relaxed period check of `Dataset` and a rule for zero exposure (row 6). |
| 57 | `full_term` without a source | v0.4 | frozen by default (O6, D-177) | `full_term` has no source and carries most of the recorded excess exposure ($\mathbb E[\tilde D - D] \approx 101.85\,\varepsilon$ days at `full_year_share` 0.25), while $\varepsilon$ is matched on the share of records above 1 only. |
| 58 | MNAR on λ | v0.4 | deferred to 1.x, additive | Missing values never depend on λ, the claims or the frailty; missingness driven by λ would be a fourth value of `missing_mechanism`. |
| 59 | Constants of D-132 without a source | v0.4 | frozen by default (O6, D-177) | The constants of D-132, every level-4 value (§13.10) and the thresholds of the level-4 tuning rule have the status `frozen, no source`; the freMTPL2 aggregates of D-132 are the sourced numbers. |
| 60 | Missing rates under covariate drift | v0.4 | frozen by default (O6, D-177) | Under covariate drift the realised MAR and MNAR shares move away from `missing_rate` (up to about +3.4 % and −6 % relative at $\xi = 1$); the card reports the achieved shares. |
| 61 | MAR reads the clean anchors | v0.4 | frozen by default (O6, D-177) | MAR reads the clean anchors: with `error_rate` > 0 it is "MAR given the clean anchors", not MAR in the observed data. |
| 62 | The `history` block | v0.4 | frozen by default (O6, D-177) | The `history` block, a missing bonus-malus, is the least realistic source of missing values and is kept. |
| 63 | Mid-rank tables across platforms | v0.4 | answered (D-177) | Golden snapshots pin the masks; gate G2 (§14.13) runs every snapshot on three systems before the tag, and a difference found there is repaired in the numerics of the generator as the last data change before the freeze (D-177). |
| 64 | Errors and duplicates independent of the features; copies visible | v0.4 | frozen by default (O6, D-177) | A copy has the id $10^9$ + `policy_id` and no claims, so copies can be told by their ids; input errors and duplicates do not depend on the features. Re-keyed copies (a second id space) would be a new contract. |
| 65 | Silent imputation | v0.4 | deferred to 1.x, additive | The baselines always impute missing values (D-127); a strict option, an argument whose default keeps imputation, may be added in a minor release. |
| 66 | No `Task.defects` | v0.4 | deferred to 1.x, additive | Defects are found by comparing a dataset with `Task.clean_data`; a `Task.defects` computed that way may be added in a minor release. |
| 67 | Cards of schema 3 refused | v0.4 | answered (D-178) | As row 30: cards are read from schema 4 on; schemas 1–3 stay refused. |
| 68 | The frequency check of §13.12 | v0.4 | deferred to 1.x, additive | The level-4 frequency check compares the claim draw with the period truth, not the calibration of β₀; a β₀ check (the $\tau = 0$ truth on $R$ against `target_freq`) may be added as a test. |
| 69 | L4.2 for `GammaGLM` | v0.4 | stale (no longer applies) | The tuning rule ran (D-140): `missing_rate` 0.10 at its cap and `error_rate` 0.045, with `GammaGLM` confirmed at 4.02 sd against 4; L4.2 holds for `GammaGLM` in 20 of 20 acceptance worlds (§13.12). |
| 70 | Citations quoted from memory | v0.4 | answered (D-180) | Only verified references enter the documentation and the preprint: each bibliography entry carries a dated verification record (the BibTeX field `verified`, D-207), a test refuses a citation key without one, and an unverified reference is dropped. |

Counts: answered 11 (rows 4, 5, 7, 8, 13, 30, 33, 34, 63, 67, 70); frozen
by default 29; deferred to 1.x, additive 25; post-1.0 track 1 (row 51);
stale 4 (rows 29, 39, 44, 69); open 0. No row is open: D-071, the one item
that had no default before 2026-12-17, is answered by D-179, and the items
whose evidence comes from a run that has not happened yet (the D-179 run,
gate G2 for row 63) are answered in rule; their results are reported in
§10.10 and §14.14.

#### 14.12.3 Items recorded outside §11

Open notes of the decision records and of the stage reports that §11 does
not list. Status values as in §14.12.1, plus "done in this stage" (the
disposition names the run or the change), "owner action" and "a fact".

| Item | Record | Status | Disposition |
| --- | --- | --- | --- |
| Integral floats accepted for integer knobs and `n_policies` | D-029 | answered (D-175) | Accepted at 1.0 and kept for major 1. |
| NaN in `Report` fields and `None` in `to_dict()` for an undefined value | D-032 | answered (D-175) | Kept. |
| Names of the `Report` and `Calibration` fields; the printed table | D-035 | answered (D-175, D-176) | Field names and `to_dict()` keys are covered by the contract; the printed `Report` table and every `repr` are not. |
| Exports of `insbench.baselines` and the members beyond the overview's list | D-039 | answered (D-175) | The 12 names of `insbench.baselines.__all__` are stable; members and their verdicts are in §14.10. |
| `insbench.config.check_copy_ids` public or private | D-144 | answered (D-175) | `insbench.config` is internal by declaration; the name stays where it is. |
| Pickles across versions | D-150 | answered (D-176) | Not supported: a pickle loads only with the insbench and pandas versions that wrote it. |
| Status line of D-027 ("awaits the owner's approval") | D-027 | answered (D-177) | The saturation is owner-approved with the revision of 2026-12-12; the status line is replaced (§14.12.4). |
| Status line of D-028 | D-028 | stale (no longer applies) | D-028 is superseded by D-053; the status line is replaced (§14.12.4). |
| `PoissonGLMM` on a separated or near-singular fixed part returns a "converged" fit (a Score of −6.03e109) | D-117 | deferred to 1.x, additive | A refusal is a baseline behaviour that a minor release may add (D-176); the baselines page states the case. |
| Help texts of the marker `drift` and of `--rundrift` | D-124 | stale (no longer applies) | Both say about 0.5–1 h and about 5 GB, as measured. |
| An hc column missing on every training row with claims | D-147 | deferred to 1.x, additive | It gets an all-ones indicator, collinear with the intercept, and the flat engine reports a singular design; §13.9 does not cover it, and it is unlikely at any rate on offer. A rule may come in a minor release. |
| Time and memory of `insbench generate --level 4` at 1 000 000 policies | D-152 | done in this stage | Measured in the closing run (package CLOSE): `benchmarks/generation.py` at level 4 against the budget of 10 s and 2 GB, and one `insbench generate --level 4` at 1 000 000 policies (wall time and peak resident memory); both reported with the stage. |
| Docstring of `_recomputed_excess` (log1p form) | D-154 | done in this stage | A text fix in `tests/test_acceptance_v04.py`; no test changes. No implementation package owns that file: to be fixed by the package CLOSE, recorded as D-187+. |
| Fast-suite cost of the v0.4 tests (+90–100 s) and the 6.1 GB of the job `v04` | D-155 | answered (D-181) | Both stay; the job `v04` is one of the weekly jobs. |
| Runtime of `pytest --runslow` for v0.3 and v0.4 (`AGENTS.md`) | — | done in this stage | Measured in the closing run and written to `AGENTS.md`. |
| `bonus_malus` and `vehicle_brand` not paired across `dependence_strength` | D-055 | frozen by default (O6, D-177) | Pairing them changes data under an override that 1.0 accepts, so it cannot come in 1.x. |
| Golden level-2 files of 1.26 MB each | D-049 | deferred to 1.x, additive | They may be shrunk in a later release; no generated data depend on it. |
| Copyright holder "The insbench contributors" | D-002 | owner action | The owner may replace it before the repository becomes public at rc1 (D-185). |
| No TODO, FIXME, XXX or HACK marker; no `xfail` | — | a fact | At the opening of the stage none exists in `insbench/`, `tests/` or `benchmarks/`: the open items of the code are those of §11 and of this section. |
| Documentation site (overview: mkdocs-material) | — | done in this stage (D-180) | A mkdocs-material site under `docs/` (extra `docs`). |

#### 14.12.4 Readings taken

| Reading | Decision | Status after 2026-12-17 |
| --- | --- | --- |
| The test part of a hidden task publishes `start_date` besides the features and the recorded exposure, against the overview's "only the features and the exposure of the test part are published" | D-160, D-161 | owner-approved (O5): the overview's sentence gains "and the start date" (§14.6) |
| The postcode, drawn by a Gaussian construction on the latent normal of `density`, is a fixed conditional distribution in the DAG, so the overview's "without copulas" stands | D-095 | confirmed by the owner's freeze decision of 2026-12-17 (O6, D-177) |
| The noise sd of the tuning rules is measured on `dgp_seed` 0 with `seed` 1–20, as a reading of D-090: worlds that share `seed` 0 share their portfolio (D-058) and cannot measure sample noise | D-107; used by D-140 | confirmed by the owner's freeze decision of 2026-12-17 (O6, D-177) |
| The driver-age U of level 1 is exaggerated on purpose: about 4.9 at age 20 and 4.8 at age 90 against the minimum (medians over `dgp_seed` 0–99, range 2.9–9.2), where real portfolios show roughly 1.5 to 2 (both rough figures without a source) | D-053 | frozen by default (O6, D-177): a property of the benchmark, so that non-linear shapes carry a measurable share of the attainable Score; not a calibration claim |
| κ = −0.12 comes from a continuation of the pre-registered candidate list after it was exhausted | D-107, D-125 | frozen by default (O6, D-177): a stress setting (row 32) |
| The level-4 rates `missing_rate` 0.10 (at the cap of the candidate list) and `error_rate` 0.045, confirmed through `GammaGLM` at 4.02 sd against 4 | D-139, D-140 | frozen by default (O6, D-177): level 4 is a stress test of robustness, not a portrait of real data quality; 40.5 % of its records have a missing value (`dgp_seed` 0, `seed` 0, 200 000 policies; D-139) and 4.5 % of the eligible cells are selected for an input error in expectation (§13.4) |
| The saturation $\operatorname{sat}(v) = 3\tanh(v/3)$ of every standardised summand | D-027 | owner-approved with the revision of 2026-12-12 (the overview's `nonlin`: "Every summand is standardised and saturated (D-027)"); frozen (D-177) |
| `target_sev` = 2 000, chosen by the owner on 2026-12-12 as a provisional value without a source | D-064 | frozen, no source (O6, D-177): a unit, not a calibrated mean claim (row 14) |

The status lines of D-027 and D-028 in `docs/decisions.md` (the line right
after each heading) read "Status: deviates from the overview; awaits the
owner's approval." From 2026-12-17 they read:

- D-027: "Status: approved with the owner's revision of 2026-12-12 (the
  overview's `nonlin` item reads "Every summand is standardised and
  saturated (D-027)"); frozen by the owner's freeze decision of 2026-12-17
  (D-177)."
- D-028: "Status: superseded by D-053 (reverted); no approval is pending."

#### 14.12.5 Open questions of the overview

The overview's "Open questions to the human", in its order, and their
status after 2026-12-17:

| Question | Status | Decision |
| --- | --- | --- |
| Final name | not decided: `insbench` stays the working name; the owner fixes it with the first upload to PyPI, which is the owner's release step (§14.13) | — |
| Code licence (checked) | answered before: MIT for the code, CC0 for generated data | D-002 |
| Language (checked) | answered before: English | D-003 |
| Calibration targets and their sources | frozen by default (O6): every constant without a source is `frozen, no source` (§14.12.6) | D-177 |
| Whether to contact the author of insurance-datasets | not done; the owner's; nothing in the stage depends on it | — |
| Where to keep the hidden seeds and host the leaderboard | answered (O4): the hidden seeds derive from one master key (D-159), kept as an environment secret of GitHub Actions plus one offline copy held by the owner; scoring unattended in Actions; ledger on the branch `leaderboard-data`; site on GitHub Pages. No key exists until the owner creates one (owner's runbook, step 17); the lead never creates, sees or stores a real key | D-186 |
| v0.2: D-071 | answered (O8): 1 000 000 policies, worlds 1000–1019 and 5000–5019 (§10.10) | D-179 |
| v0.2: sources for `target_sev` and the claim-size distribution | frozen by default (O6) | D-177 |
| v0.3: the copula reading of D-095 | confirmed (O6; §14.12.4) | D-177 |
| v0.3: the noise reading of D-090 | confirmed (O6; §14.12.4) | D-177 |
| v0.3: sources for the constants of D-091 and the other owner choices of §11 | frozen by default (O6); each item has its row in §14.12.2 | D-177 |
| v0.4: sources for the constants of D-132 and the other owner choices of §11 | frozen by default (O6); each item has its row in §14.12.2 | D-177 |

#### 14.12.6 Calibration statuses

From v1.0 every Status cell of `docs/calibration.md` except one pointer row
holds one of three values (D-177); a qualifier after a semicolon is kept,
for example `frozen, no source; tuned (D-140)`:

| Status | Meaning | Rows at 9b877de |
| --- | --- | --- |
| `sourced` | the value is set from a cited source; the source and the exact computation are recorded | 2: the sentinel value 99, and the overlap range 1..83 days (both from the freMTPL2 aggregates of D-132) |
| `frozen, no source` | a design choice of the generator without a source, frozen for insbench 1.x by the owner's decision of 2026-12-17; another choice needs a new major version and a new suite | 74: the 64 rows marked "provisional" in any variant (61 distinct constants: `exposure_error_rate` and `duplicate_rate` at level 4 are listed twice, and one row points back to the portfolio table), and the 10 feature marginals marked "needs source" (the current generator value is the frozen value) |
| `not calibrated` | no target exists; the achieved values of generated portfolios are reported only | 3: the share of policies with at least one claim; the claim-amount quantiles, coefficient of variation and share of the largest claims; corr(log λ, log `mu_true`) |

The 80 rows with a Status cell at 9b877de are these 79 and one pointer row
(the frequency, portfolio and hc knobs of level 4, "as in the tables above
and the v0.3 section"), which keeps its text. The nine freMTPL2 aggregates
of D-132 have no Status cell: they are the sources. A value derived exactly
from a sourced aggregate by a model assumption keeps that fact as its
qualifier (`exposure_error_rate` at level 4: `frozen, no source; derived
exactly from the sourced share of exposure above 1 (D-138)`). The constants
of the wide family (D-172) enter with the status `frozen, no source` at
their registration (D-174, §14.2). The opening paragraph of
`docs/calibration.md` calls every unsourced value a design choice frozen
for insbench 1.x (D-177) where it now says "provisional working value", and
its "Status values" paragraph becomes:

> Status values (from v1.0, D-177): **sourced** (the value is set from a
> cited source; source and computation are recorded), **frozen, no source**
> (a design choice of the generator without a source, frozen for insbench
> 1.x by the owner's decision of 2026-12-17; another choice needs a new
> major version and a new suite), **not calibrated** (no target exists; the
> achieved values of generated portfolios are reported only).

`docs/limitations.md` has one line that covers every `frozen, no source`
constant (the sentence of row 1). In §1–§13 a constant marked *(prov.)*
has the status `frozen, no source` from v1.0; the marks are not edited,
since those sections are the record of their stages. In §14, *(prov.)*
keeps its meaning: a number fixed later by the run named with it.

#### 14.12.7 `MAX_CONDITION`

`MAX_CONDITION` $= 10^4$ (`insbench/components/_numerics.py`) stays
(D-177). It guards against degenerate designs; it is not a reproducibility
bound: a world whose centred, scaled least-squares design has a 2-norm
condition number $\kappa$ above it raises `WorldError` (§5.1). LAPACK builds
differ in the fitted function by about $10^{-16}\kappa^2$ at worst, so the
relative tolerance $10^{-10}$ of the data clause (§14.11) holds for every
admissible world only up to $\kappa \approx 10^3$. Lowering the guard to
$10^3$ is not taken: a `dgp_seed` that builds a world in 1.0 must build the
same world in every 1.x (row 8), and the stability page promises the float
tolerance for the verified environments, not per world (D-176, D-177).

Measured so far (a probe of the design review, not re-run by the lead; tuning worlds `dgp_seed` 0–29, `seed` 0,
levels 1, 2 and 4, 1 170 solves, `world_structure` `"narrow"`): largest
$\kappa$ 22.4 (the `inter` fit), medians 8.6 to 11.4 by kind of fit. The
measurement of record, the largest $\kappa$ over `dgp_seed` 0–99 at levels
0–4 under both values of `world_structure`, is made in step 1 of D-174 and
recorded in §14.2, with the count of `WorldError`.

#### 14.12.8 Not delivered in this stage, and why

| Item | Why not in this stage | Where it is done |
| --- | --- | --- |
| The hidden half of `suite-2027.1`, its manifest, and the clause "generation of the whole suite is reproduced in CI" (gate G5) | it needs the owner's master key, which the lead never creates (D-186), and runners (D-185) | the owner's release steps: hidden build at the merge of "Release 1.0.0", the manifest commit, G5, then the tag (D-164); checklist X11 (§14.14) |
| Gates G1–G4 and G6 on runners, including the cross-platform run of the golden snapshots of v0.3 and v0.4 (G2) | Actions refuses jobs until the owner repairs billing (D-185); rc1 is verified locally (L1–L3, macOS arm64 only) and reported "accepted locally" | X9 (§14.14) |
| A live leaderboard | built and rehearsed with `LocalForge` and the practice key; the leaderboard of `suite-2027.1` stays off (`LEADERBOARD_ENABLED` unset) until the owner switches it on at runbook step 25; only the owner's practice round on `suite-practice` runs before (D-167, D-186, D-202) | X13 |
| Baseline results on the hidden cells | scored by the leaderboard workflow like any entry, after the hidden build and the publication of the suite; the stage commits the table of the 48 open tasks (D-182) | the reference entries when the leaderboard opens |
| An outside participant on `suite-2027.1` | the real suite exists only after the release; the clause "an external participant submits a result without help" is shown on the practice leaderboard by an outside person whom the owner finds | X10; on `suite-2027.1` by the first submission after the release |
| Learning curves on suite cells | a cell has one size (200 000 policies, D-158); curves over $n$ for levels 0–4 exist from §9, §10.10, §12.12 and §13.12 (D-182) | — |
| Review by practising actuaries (the overview's mitigation of "this is toy data") | none took place; the freeze takes the constants as design choices (O6); the preprint states that no such review took place | the owner; a change it suggests needs a new major version or a knob off by default |
| Co-maintainers (the overview's mitigation of the one-person risk) | none recorded | the owner |
| More calibration on aggregates | declined by the freeze decision (O6) | a new major version |
| Tag `v1.0.0`, the upload to PyPI, the public repository, the publication of the suite release and of the preprint | owner actions (D-164, D-185) | the owner's release steps |
| Contact with the author of insurance-datasets | the owner's question | the owner |
| The ten-minute quickstart by the human (acceptance of v0.1) | never recorded | X10 is its external analogue |

The D-071 criterion is delivered: it runs once in this stage as decided
(D-179) and its result is recorded in §10.10 as measured.

### 14.13 CI, release process and gates

Decisions: D-181 (workflows and gates), D-164 (release order), D-185
(owner-approved: how CI runs during the stage), D-186 (owner-approved: key
custody and the home of the leaderboard, for the environments named here),
D-179 (owner-approved: D-071), D-176, D-177, D-180, D-183, D-184. The
owner's clicks and commands are the runbook `docs/release.md`; this section
names its steps and does not repeat them.

#### 14.13.1 Rules for every workflow

- **Actions pinned by commit SHA.** Every `uses:` of a remote action is
  `<owner>/<repo>[/<path>]@<40 hex>`, followed by a comment that names the
  release, for example `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
  # v7.0.1 (tag v7)` and `astral-sh/setup-uv@c18668ad3cf93ea998bef934396af7bb5c839dc7
  # v10.2.0`. A local action is `./.github/actions/<name>`. Actions used:
  `actions/checkout`, `astral-sh/setup-uv`, `actions/upload-artifact`,
  `actions/download-artifact`, `pypa/gh-action-pypi-publish` (and those of
  §14.9). A SHA is looked up from the tag at implementation time and is
  changed only by a commit that names the new release.
- **Fixed runner labels:** `ubuntu-24.04`, `macos-15` (arm64), `windows-2025`;
  never a `-latest` label. Private repositories get 2 vCPU and 8 GB on Linux
  and Windows, public ones 4 vCPU and 16 GB; `macos-15` has 3 vCPU and 7 GB
  either way; a job runs at most 6 h (GitHub documentation read on
  2026-12-17, not exercised).
- Every workflow declares top-level `permissions:` (`contents: read`, or
  `permissions: {}` where §14.9 says so) and widens them per job only;
  every job has `timeout-minutes`; every checkout has
  `persist-credentials: false` except the two ledger checkouts of
  §14.9.2 (`reserve` and `record` of `leaderboard-score.yml`); no
  workflow uses `pull_request_target`; a workflow that names a key
  environment uses no cache and checks out no pull-request code (D-183).
- Python comes from `astral-sh/setup-uv` with `python-version` and
  `activate-environment: true`. A tool run with `uvx` names an exact
  version (`uvx --from twine==<X.Y.Z> twine ...`).
- `env`: `HYPOTHESIS_PROFILE: ci`, `FORCE_COLOR: "1"` in `ci.yml` and
  `nightly.yml`.
- Static tests: `tests/test_hygiene.py` (OPEN; every workflow parses, pins
  actions by SHA, declares `permissions`; the key-environment rules),
  `tests/test_workflows.py` (WF; the table of §14.9.1 for every workflow and
  the rules of §14.9.13) and `tests/test_release_files.py` (REL; the rules of
  §14.13.2-§14.13.4 that are specific to `ci.yml`, `nightly.yml` and
  `release.yml`: no `-latest` label, a `timeout-minutes` on every job, the
  condition of `test-os`, the `golden-numpy` matrix, the tag pattern and the
  `publish` job). PyYAML is in the `dev` extra, so these tests never skip.

#### 14.13.2 `ci.yml`

Name `CI`. Triggers: `push` to `main`; `pull_request` with
`paths-ignore: ["leaderboard/submissions/**"]` (a submission pull request is
never merged and needs no code checks; no other path is ignored, because a
required check that never starts blocks a merge); `workflow_dispatch`;
`schedule: [{cron: "37 4 * * 1"}]` (weekly, Mondays 04:37 UTC
*(prov.)*). `concurrency`: `group: ${{ github.workflow }}-${{ github.ref
}}`, `cancel-in-progress: ${{ github.event_name == 'pull_request' }}`.
`permissions: {contents: read}`.

| Job | Check name | Cells | Install | Command | Timeout (min) |
| --- | --- | --- | --- | --- | --- |
| `lint` | `Lint and types` | `ubuntu-24.04`, Python 3.14 | `uv pip install -e ".[dev,baselines]"` | `ruff check .`; `ruff format --check .`; `mypy` | 15 *(prov.)* |
| `test` | `Test (Linux, Python <p>)` | `ubuntu-24.04` × Python 3.11, 3.12, 3.13, 3.14 | `-e ".[dev,baselines]"`, plus `parquet` on 3.14 | `python -m pytest --cov` (coverage ≥ 90 %, `pyproject.toml`) | 60 *(prov.)* |
| `core-only` | `Core dependencies only (Python 3.12)` | `ubuntu-24.04`, Python 3.12 | `-e ".[dev]"`; asserts that statsmodels, patsy, lightgbm and pyarrow are absent | `python -m pytest` | 45 *(prov.)* |
| `minimum-versions` | `Minimum versions (Linux, Python 3.11)` | `ubuntu-24.04`, Python 3.11 | `--resolution lowest-direct -e ".[dev,baselines]"` | `python -m pytest` | 60 *(prov.)* |
| `golden` | `Golden (<os>, Python <p>, <resolution>)` | {`ubuntu-24.04`, `macos-15`, `windows-2025`} × {Python 3.11 with `lowest-direct` (numpy 2.1), Python 3.14 with `highest`}: 6 cells | `--resolution <resolution> -e ".[dev]"` (no LightGBM, so no OpenMP on macOS) | `python -m pytest tests/golden tests/test_rng.py tests/test_frozen.py tests/test_reproducibility.py` | 30 *(prov.)* |
| `golden-numpy` | `Golden (Linux, numpy <m>)` | `ubuntu-24.04`, Python 3.13 × numpy 2.2, 2.3, 2.4 | `-e ".[dev]" "numpy==<m>.*"` | `python -m pytest tests/golden tests/test_rng.py tests/test_frozen.py` | 30 *(prov.)* |
| `test-os` | `Test (<os>, Python <p>, <resolution>)` | {`macos-15`, `windows-2025`} × {Python 3.11 `lowest-direct` with `dev,baselines`; Python 3.14 `highest` with `dev,baselines,parquet`}: 4 cells; `brew install libomp` on macOS | as in the cell | `python -m pytest` | 90 *(prov.)* |
| `docs` | `Documentation site` | `ubuntu-24.04`, Python 3.14 | `-e ".[docs]"` | `python -m leaderboard.build_site` with the arguments of its step in `pages.yml` (§14.9) and an empty results directory, then `mkdocs build --strict` | 20 *(prov.)* |
| `package` | `Package` | `ubuntu-24.04`, Python 3.14; checkout with `fetch-depth: 0` | none before the build | `uv build --build-constraints leaderboard/env/build.txt --require-hashes`; `uvx --from twine==<X.Y.Z> twine check --strict dist/*`; `python tools/release_check.py dist dist`; `python tools/release_check.py source --dry-run`; the wheel smoke test below | 20 *(prov.)* |

- **Private and public matrix** (D-185). `test-os` has the job condition
  `if: ${{ !github.event.repository.private || github.event_name !=
  'pull_request' }}`. While the repository is private, `test-os` runs on
  pushes to `main`, by hand and weekly, and not on pull requests; every
  other job runs on every pull request, so the golden snapshots of all three
  systems at both ends of the range are checked on every pull request
  (invariant 1). Once the repository is public the same file runs every job
  on every pull request; no edit is made when it becomes public.
- **`golden-numpy` matrix** equals the pairs of `VERIFIED_NUMPY` other than
  the first and the last (§14.11.4); `tests/test_release_files.py` checks
  it.
- **Wheel smoke test** (step of `package`):
  `uv venv "$RUNNER_TEMP/wheel-env"`, `uv pip install --python
  "$RUNNER_TEMP/wheel-env" dist/*.whl`, then in that environment
  `python -c "import insbench; print(insbench.__version__,
  len(insbench.make_task(0, n_policies=1000).data))"` and `insbench
  --version`.
- **Required status checks** of the ruleset `main` (runbook step 9): the
  check names of every cell of `lint`, `test`, `core-only`,
  `minimum-versions`, `golden`, `docs` and `package`, as listed above with
  the matrix values filled in (for example `Test (Linux, Python 3.11)`,
  `Golden (macos-15, Python 3.14, highest)`). `golden-numpy` and `test-os`
  are not required.
- Cost while private: at $0.006 (Linux), $0.010 (Windows) and $0.062
  (macOS) per minute (GitHub's billing page, read 2026-12-17), a
  pull-request run of this matrix is estimated at about $1.0 *(prov.)*,
  against $2.41 for the matrix of 0.4 as measured on the v0.2 tree; the
  first run measures it.

#### 14.13.3 The weekly workflow `nightly.yml`

The file keeps its name; `name: Weekly`. Triggers: `schedule: [{cron:
"17 3 * * 1"}]` and `workflow_dispatch`. Every job: `ubuntu-24.04`,
Python 3.14, `uv pip install -e ".[dev,baselines,parquet]"`.

| Job | Command | Content | Timeout (min) |
| --- | --- | --- | --- |
| `slow` | `python -m pytest --runslow` | the fast suite, the statistical tests and the acceptance of v0.1 and v0.2 on `dgp_seed` 1000-1019 (§9, §10.10), including the D-071 criterion on 1,000,000 policies in 1000-1019 and in 5000-5019 (D-179, two tests of `tests/test_acceptance.py`) | 120 *(prov.)* |
| `v03` | `python -m pytest --runslow --runv03 --rundrift -m v03_acceptance` | the v0.3 acceptance on 2000-2019 (§12.12), the drift criterion included (its tests carry `v03_acceptance` and `drift`) | 300 *(prov.)* |
| `v04` | `python -m pytest --runslow --runv04 -m v04_acceptance` | the v0.4 acceptance on 3000-3019 (§13.12) | 120 |
| `wide` | `python -m pytest --runslow --runwide -m wide` | W2, W3, W5 on 4000-4019 and 10000-10999 (§14.14); the step has `if: ${{ hashFiles('tests/test_acceptance_wide.py') != '' }}`, so the job is green and empty until the registered tests exist and under the no-go outcome of D-174 | 350 *(prov.)* |
| `prerelease` | `uv pip install --prerelease allow -e ".[dev,baselines,parquet]"`; `python -m pytest --runslow --ignore=tests/test_acceptance.py` | upcoming numpy, scipy and pandas releases; `continue-on-error: true`; the early warning of §14.11.4 | 30 |

- There is no `d071` job and no `d071` marker (D-179): the D-071
  criterion is an ordinary slow test inside `slow`.
- Memory: the drift criterion (5.9 GB footprint) and `v04` (6.1 GB peak,
  D-154) fit the 8 GB of a private Linux runner only just; `wide` is
  unmeasured *(prov.)*. If a job exceeds its timeout or memory on its first
  run, it is split into a matrix over levels; no test is changed.
- Public repositories: GitHub disables scheduled workflows after 60 days
  without activity (runbook step 26).

#### 14.13.4 `release.yml`

Name `Release`. It builds on demand and publishes only from a tag, with the
owner's approval (D-181).

```yaml
on:
  push:
    tags: ["v[0-9]+.[0-9]+.[0-9]+"]
  workflow_dispatch:
    inputs:
      dry_run:
        description: "build and check only; publishing happens only from a pushed tag"
        type: boolean
        required: true
        default: true
permissions:
  contents: read
concurrency: {group: release, cancel-in-progress: false}
```

| Job | Needs | Runner, timeout | Permissions, environment | Steps |
| --- | --- | --- | --- | --- |
| `build` | | `ubuntu-24.04`, 20 *(prov.)* | `contents: read` | on `workflow_dispatch` with `dry_run` false: fail with `release.yml publishes only from a pushed tag vX.Y.Z; run it with dry_run=true`; checkout (`fetch-depth: 0`); setup-uv, Python 3.14; on a tag push `python tools/release_check.py source --tag "$GITHUB_REF_NAME"`, on dispatch `python tools/release_check.py source --dry-run`; `uv build --build-constraints leaderboard/env/build.txt --require-hashes` (this wheel later runs beside the key, §14.9.7); twine check; `python tools/release_check.py dist dist`; the wheel smoke test of §14.13.2; `actions/upload-artifact` (name `dist`, `retention-days: 7`) |
| `publish` | `build` | `ubuntu-24.04`, 15 *(prov.)* | `id-token: write` only; `environment: {name: pypi, url: "https://pypi.org/p/insbench"}`; `if: github.event_name == 'push' && github.ref_type == 'tag'` | `actions/download-artifact` (name `dist`, path `dist`); `pypa/gh-action-pypi-publish` (trusted publishing; no token is stored) |
| `draft-release` | `publish` | `ubuntu-24.04`, 10 *(prov.)* | `contents: write` | checkout; `actions/download-artifact` (name `dist`, path `dist`); `python tools/release_check.py notes "$GITHUB_REF_NAME" > "$RUNNER_TEMP/notes.md"`; `gh release create "$GITHUB_REF_NAME" --draft --verify-tag --title "insbench <version>" --notes-file "$RUNNER_TEMP/notes.md" dist/*` with `GH_TOKEN: ${{ github.token }}`; the owner publishes the draft |

- The artifact is called `dist`, without the number of the attempt that §14.9.1
  asks for, so that `publish` can be started again alone with the files that
  `build` checked (not tried).
- No rc tag exists: `1.0.0rc1` and later rcs are versions in the tree,
  never tags and never uploads (D-181). The first upload is `1.0.0`.
- An agent cannot publish: the environment `pypi` needs the owner's
  approval for every run and deploys only for tags `v*` (runbook step 12);
  PyPI accepts the upload only from the trusted publisher that the owner
  registers (repository, `release.yml`, environment `pypi`; runbook step 15);
  the tag ruleset `release-tags` lets only the owner create, update or
  delete tags `v*` and `suite-*` (runbook step 9). The suite release has
  the tag `suite-2027.1` at the builder commit X (§14.13.7).
- Tests (`tests/test_release_files.py`): the tag list is exactly
  `["v[0-9]+.[0-9]+.[0-9]+"]`; `dry_run` is a boolean with default true;
  `id-token: write` occurs only in `publish`, which has the environment
  `pypi` and the tag condition; `contents: write` occurs only in
  `draft-release`.

#### 14.13.5 Gates and local checks

**Gates.** A version `X.Y.Z` is tagged only when G1-G7 hold and the
release record on `main` says so (§14.13.8). The tagged commit is, for
1.0.0, the manifest commit X+1 of §14.13.7 (D-164), and for a release
without a new suite the release merge. G1-G3, G5 and G6 run on the tagged
commit; G4 and G7 run on it or, for 1.0.0, on X (X..X+1 changes only the
manifest and `CHANGELOG.md`, M1), so that the weekly jobs can start while
the hidden build waits for approval.

| Gate | Check | Where |
| --- | --- | --- |
| G1 | lint and types; the fast suite with coverage ≥ 90 % on Linux for Python 3.11-3.14; core dependencies only; minimum versions | `ci.yml`: `lint`, `test`, `core-only`, `minimum-versions` |
| G2 | every golden snapshot and the frozen manifest of major 1 on `ubuntu-24.04`, `windows-2025` and `macos-15`, at the lower bounds (Python 3.11, numpy 2.1) and the newest versions (Python 3.14); on Linux at every other pair of `VERIFIED_NUMPY` | `ci.yml`: `golden`, `golden-numpy` |
| G3 | the fast suite on macOS and Windows, at the newest versions and the lower bounds | `ci.yml`: `test-os` |
| G4 | the jobs `slow`, `v03`, `v04` and `wide` green, started by `workflow_dispatch` | `nightly.yml` |
| G5 | `suite-2027.1` regenerated and verified at commit X+1, both halves: "Suite (open)" (the 48 open tasks on three systems at both ends of the numpy range, by column digest) and "Suite (hidden)" in mode `verify` (the 72 hidden tasks). A run of "Suite (hidden)" whose summary says `manifest not complete` is green and verified nothing: it does not count | `suite-open.yml`, `suite-hidden.yml` (§14.9) |
| G6 | `mkdocs build --strict`; `uv build`, twine check, `release_check dist` and `source`, the wheel smoke test; in the fast suite the API snapshot, deprecation, documentation and release-file tests | `ci.yml`: `docs`, `package`, `test` |
| G7 | the D-071 criterion as decided on 2026-12-17 has been run and reported (D-179): its two tests (1,000,000 policies; worlds 1000-1019 and 5000-5019) ran locally before rc1 (X12 of §14.14) and in the run of `slow` that G4 names, and §10.10, `docs/acceptance.md` and the release record state the result per world, pass or fail | lead (X12); `nightly.yml`: `slow` |

- **G2 fails.** The difference is classified (exact column, or a float
  beyond rtol 1e-10) and the platform-sensitive operation is found (the
  linear algebra of `insbench/components/_numerics.py` and
  `_features.py`, the FFT of `insbench/components/spatial.py`). The code
  is fixed so that the output of the reference environment (macOS arm64,
  CPython 3.12, numpy 2.5.3: the repository's environment, where the
  snapshots were written) is kept. If no such fix exists, the repair changes data
  before the freeze: the snapshot is regenerated, `frozen_major_1.json`
  changes in the same commit, and the change is the last entry under "Data
  changes" before 1.0.0 (D-177). After the tag no data change is possible
  within major 1.
- **G4 and G7 when a D-071 world fails.** The failure is reported as a
  failed criterion and investigated in the generator or the estimator;
  the threshold, the size and the world lists do not change (invariant 9,
  D-179). G7 holds (run and reported). G4 holds when the only failed tests
  of `slow` are the D-071 tests; the release record then writes `green
  except the D-071 criterion (G7)` for G4.

**Local checks** (D-181). Run by the lead in throwaway
environments in a scratch directory, never in the repository's `.venv`;
no Linux and no Windows run is possible locally (no container runtime).

| Check | Commands | Stands in for, until CI runs |
| --- | --- | --- |
| L1 | `uv venv --python 3.11`; `uv pip install --resolution lowest-direct -e ".[dev,baselines]"`; `pytest` on the modules below, then the fast suite | the lower-end macOS cell of `golden`; `minimum-versions` on one system |
| L2 | per numpy 2.2, 2.3, 2.4: `uv venv --python 3.13`; `uv pip install -e ".[dev]" "numpy==2.<m>.*"`; `pytest` on the modules below | `golden-numpy`, on macOS arm64 |
| L3 | `uv python install cpython-3.12-macos-x86_64`; a venv on that interpreter (x86-64 wheels, under Rosetta 2); `uv pip install -e ".[dev]"` (LightGBM does not load there: no x86-64 `libomp`); `pytest` on the modules below | the x86-64 code paths of numpy and scipy (not AVX-512, not glibc, not the Windows runtime) |
| L4 | `uv build --build-constraints leaderboard/env/build.txt --require-hashes`; twine check; `release_check dist dist`; `release_check source --dry-run`; the wheel smoke test | `package`; the `build` job of `release.yml` |
| L5 | the site command of §14.9 on an empty results directory; `mkdocs build --strict`; `mkdocs serve`, read by the lead | `docs` |

- The modules of L1-L3 are `tests/golden`, `tests/test_rng.py` and
  `tests/test_frozen.py`; from the run after CARD5 on also
  `tests/test_reproducibility.py`, `tests/test_card.py`,
  `tests/suite/test_keyed.py` and `tests/test_wide_world.py`, which hold the
  schema-4 card fixtures, the keyed-stream goldens and the wide worlds
  (D-210).
- L1-L3 run in wave 0 on the untouched v0.4 data, so that a platform or
  numpy difference is found before anything new is pinned; again after
  CARD5 and before rc1 (X8 of §14.14). L4 and L5 run before rc1 (X7).
- A mismatch in L1-L3 stops the stage: it is a generator bug found before
  the freeze, repaired by the rule of G2.
- `VERIFIED_NUMPY` at rc1 is what L1, L2 and the reference environment
  verified (§14.11.4).
- A local check never marks a gate as passed: L1-L3 reduce the risk of G2
  and do not replace it (D-184).

#### 14.13.6 `tools/release_check.py`

A script of the repository (`tools/` is checked by ruff and mypy; it is not
in the wheel, and it is in the sdist because `tests/test_frozen.py` loads
`tools/frozen_manifest.py`, D-188, D-200). It reads files and runs read-only `git` commands;
it imports no insbench module (versions are read from the files with
regular expressions). Exit status 0 if every check holds, 1 if one fails
(one line per failed check on stderr: `release_check: <id>: <text>`), 2
for invalid arguments.

```text
python tools/release_check.py source --dry-run
python tools/release_check.py source --tag vX.Y.Z
python tools/release_check.py dist DIR
python tools/release_check.py manifest-commit --suite SUITE
python tools/release_check.py notes vX.Y.Z
```

| Id | Mode | Asserts |
| --- | --- | --- |
| S1 | `source` | `__version__` in `insbench/__init__.py` matches `\d+\.\d+\.\d+((a\|b\|rc)\d+)?(\.dev\d+)?` |
| S2 | `source` | `CITATION.cff` has `version: <__version__>` |
| S3 | `source` | the classifier is `Development Status :: 4 - Beta` for a version with `.dev`, `a`, `b` or `rc`, and `Development Status :: 5 - Production/Stable` for a final version |
| S4 | `source` | `CHANGELOG.md`: with a pre-release version the first `## ` heading is `## [Unreleased]`; with a final version an `## [Unreleased]` heading is followed by `## [<version>] - YYYY-MM-DD` (a valid date) as the first dated section; the section `## Development history before 1.0` exists and the SHA-256 of its body equals the constant `PRE_1_0_HISTORY_SHA256` |
| S5 | `source` | `tests/golden/frozen_major_1.json` exists and its `major` equals the major of the version; `tests/api/public_api.json` exists |
| S6 | `source` | with a final version of major 1: `tests/api/public_api_1.0.0.json` exists and its SHA-256 equals the constant `PUBLIC_API_1_0_0_SHA256` (a string of 64 hex characters, set by the release pull request; `None` before it) |
| S7 | `source` | the pairs of `VERIFIED_NUMPY` (read from `insbench/_numpy.py`) equal the line `Verified numpy releases: ...` of `docs/stability.md`; with a final version the line has no "CI pending" label |
| S8 | `source` | for every suite whose `insbench/suite/data/<suite>/manifest.json` has status `complete` and whose `definition.json` does not say `"practice": true`, M1-M4 hold (practice suites are built at every version, §14.4) |
| T1 | `source --tag` | the tag is `v` + `__version__`, and the version is final |
| T2 | `source --tag` | the checked-out commit is an ancestor of `origin/main` (`git merge-base --is-ancestor HEAD origin/main`) |
| T3 | `source --tag` | the release record `docs/release-records/<version>.md`, read from `origin/main` (`git show origin/main:<path>`), exists, names the checked-out commit as "Tagged commit", and has the seven gate rows of §14.13.8, each with at least one run URL matching `https://github\.com/[^/]+/[^/]+/actions/runs/\d+` and the result `green` (G1-G3, G5, G6), `green` or `green except the D-071 criterion (G7)` (G4), or a text that begins `run and reported` (G7) |
| T4 | `source --tag` | `git diff --name-only HEAD origin/main` lists only `docs/release-records/<version>.md` (nothing but the record was merged after the tagged commit) |
| D1 | `dist` | DIR holds exactly `insbench-<version>-py3-none-any.whl` and `insbench-<version>.tar.gz` |
| D2 | `dist` | the wheel holds only `insbench/**` and `insbench-<version>.dist-info/**`, among them `insbench/py.typed` and `insbench/suite/data/<suite>/definition.json` and `manifest.json` for every suite directory of the source tree |
| D3 | `dist` | the metadata `Version` equals `__version__`; `Requires-Dist` names `numpy>=2.1,<3` |
| D4 | `dist` | `LICENSE` and `DATA_LICENSE` are in both files |
| D5 | `dist` | every top-level entry of the sdist is `PKG-INFO`, `pyproject.toml` or in the `include` list of `[tool.hatch.build.targets.sdist]` (which gains `exclude = ["docs/paper"]`); no path lies under `docs/paper/`, `leaderboard/`, `.github/`, `site/` or `dist/` (`tools/` ships, D-200); no file is named `*.key`, `*.truth.npz` or `.env` |
| M1 | `manifest-commit` | with B = the `generator.commit` of the suite's manifest at HEAD (the builder commit X) and E = the first commit after B on the first-parent line of HEAD (`git rev-list --first-parent --reverse B..HEAD`, first line; X+1): `git diff --name-only B E` lists only `insbench/suite/data/<suite>/manifest.json` and `CHANGELOG.md` |
| M2 | `manifest-commit` | the manifest at B has `status` `open-only` and at E `complete` |
| M3 | `manifest-commit` | every open-task entry of the manifest at E equals that at B (JSON equality) |
| M4 | `manifest-commit` | `key_commitment` at E equals that at B, and the manifest at HEAD equals that at E |
| N1 | `notes` | prints the body of the section `## [<version>] - <date>` of `CHANGELOG.md`; fails if it is missing |

Tests (`tests/test_release_files.py`, fast suite, no network): S1-S7 on
the tree; `source --tag` accepts a temporary git repository with a
matching fake final version, record and `origin/main`, and refuses a wrong
tag, a `.dev` version, a missing changelog section, a record without a
gate row and an `origin/main` that changes another file after the tagged
commit; `dist` on a minimal wheel and sdist that the test writes itself
(zip and tar, one good pair and one pair per refused case; the real build
is checked by the job `package`, since a build may need the network);
`manifest-commit` on a
temporary git repository with an allowed and a forbidden extra file; the
file `tests/api/public_api_1.0.0.json`, when it exists, has the hash
`PUBLIC_API_1_0_0_SHA256`. Tests that read `tools/`, `.github/` or
`leaderboard/` skip only when the tree is an unpacked sdist (a file
`PKG-INFO` at the root), so that the sdist's test run does not fail on
files it does not carry.

#### 14.13.7 Release order

Decision: D-164. For 1.0.0, in this order; the runbook step of each owner
action is named.

| Step | Who | What | Runbook |
| --- | --- | --- | --- |
| before | owner | creates the key in a terminal outside any agent session, stores it in the environments `suite-2027-1` and `suite-2027-1-build` and offline, and merges "suite-2027.1 key commitment", which makes the definition of `suite-2027.1` final (commitment, `sample_streams`, 72 values of `descriptor_sha256`; §14.4) | 17 |
| 7a | lead, owner | the lead prepares "Release 1.0.0": version `1.0.0`, classifier 5, `## [1.0.0] - <date>` in `CHANGELOG.md`, `CITATION.cff`, `tests/api/public_api_1.0.0.json` and `PUBLIC_API_1_0_0_SHA256`, the final `VERIFIED_NUMPY` after G2, README links to the site, the manifest of `suite-2027.1` with status `open-only` and complete open entries; the owner merges it untagged: commit X | 18 |
| 7b | owner | the hidden build at X: `suite-hidden.yml` in mode `build`, approved in the environment `suite-2027-1-build`; the workflow has no `sample_streams` input (the definition fixes it); result: a draft release `suite-2027.1` (tag `suite-2027.1` at X) with 12 archives and `manifest.json`; nothing is public | 19 |
| 7c | lead, owner | the lead opens "suite-2027.1 manifest" from the run's artifact; `release_check manifest-commit --suite suite-2027.1` holds (M1-M4); the owner merges: commit X+1 | 20 |
| 7d | owner, lead | on X+1: G5 ("Suite (open)", "Suite (hidden)" in mode `verify`) and `ci.yml` (G1-G3, G6); the weekly workflow by dispatch on X or X+1 (G4, G7); the lead writes `docs/release-records/1.0.0.md` with "Tagged commit" X+1; the owner merges the pull request, which changes only that file (commit X+2, not tagged) | 21 |
| 7e | owner | publishes the draft release `suite-2027.1` (from here the hidden training files of this key are public and the suite id is used up); tags X+1 (`git tag -s v1.0.0 -m "insbench 1.0.0" <X+1>`), which starts `release.yml`; approves `pypi`; checks `pip install insbench==1.0.0` in a fresh environment; publishes the draft GitHub release `v1.0.0` | 22, 23 |
| after | lead, owner | "Start 1.0.1.dev0" (it pins the hash of the PyPI wheel in `leaderboard/env/suite-2027.1.txt`, §14.9); opening the leaderboard | 24, 25 |

- The 1.0.0 wheel contains the complete manifest of `suite-2027.1`. The
  manifest records the builder commit X and the hash of the dependency
  lock, not the hash of the wheel that contains it (§14.6).
- A release without a new suite (1.0.1 and later) has no 7b and 7c: the
  release merge is the tagged commit, and the record is merged after it.
- Nothing may be merged into `main` between X and the tag except X+1 and
  the record (M1 and T4 refuse it).
- `main` carries version `1.0.0` untagged between 7a and 7e; nothing is
  public before the owner publishes the draft release.

#### 14.13.8 The release record

`docs/release-records/<version>.md`, one per tagged version, written by
the lead after the gates ran; the pull request that adds it changes
nothing else and is merged before the tag; `release_check` reads it from
`origin/main` (T3, T4), so the tagged commit itself does not contain it.
`docs/release-records/README.md` describes the format. Exactly:

```markdown
# Release record: insbench <version>

- Tagged commit: <40 hex>
- Release merge (X): <40 hex>
- Manifest commit (X+1): <40 hex>
- Suites: suite-2027.1 (complete)
- Verified numpy releases: 2.1, 2.2, 2.3, 2.4, 2.5
- Written: <YYYY-MM-DD>

| Gate | Workflow and jobs | Run | Result |
| --- | --- | --- | --- |
| G1 | CI: lint, test, core-only, minimum-versions | <run URL> | green |
| G2 | CI: golden, golden-numpy | <run URL> | green |
| G3 | CI: test-os | <run URL> | green |
| G4 | Weekly: slow, v03, v04, wide | <run URL> | green |
| G5 | Suite (open); Suite (hidden), mode verify | <run URL>; <run URL> | green |
| G6 | CI: docs, package, test | <run URL> | green |
| G7 | Weekly: slow, the D-071 criterion (D-179) | <run URL> | run and reported: <result per world set> |

## Local checks

| Check | Date | Versions | Result |
| --- | --- | --- | --- |
| L1 | ... | ... | ... |
```

The line "Manifest commit (X+1)" exists only when a suite manifest
completes in the release; "Verified numpy releases" equals the line of
`docs/stability.md`. The values in angle brackets are filled in; the
version list shown is an example.

#### 14.13.9 CI during the stage

Decision: D-185 (owner-approved, 2026-12-17).

- The owner repairs billing or sets an Actions budget above zero (runbook
  step 1). The repository stays private until `1.0.0rc1` and becomes
  public at rc1 (runbook step 8); Pages, environments with reviewers and
  secrets, rulesets, private vulnerability reporting and the outside
  practice round start then (runbook steps 9-14).
- The lead pushes `stage/v1.0` early and keeps a draft pull request
  `stage/v1.0` → `main` open, so that CI starts the moment billing works.
  The first runs are started by hand (runbook step 4: `ci.yml` and
  `nightly.yml` on `stage/v1.0`); red jobs are repaired inside the stage,
  and repairs after rc1 are `1.0.0rc2`, `1.0.0rc3`, ...
- While the repository is private, `ci.yml` runs the reduced matrix of
  §14.13.2 through the condition of `test-os`; the weekly workflow runs as
  in §14.13.3.
- Until Actions runs, the lead verifies with L1-L5 and says so in every
  report ("verified locally (L1–L5); CI pending"): a gate is never
  reported as passed on a local result. rc1 is reported as "accepted
  locally; X9–X11 and X13 pending" (D-184, §14.14.4).

### 14.14 Acceptance protocol for v1.0

Decisions: D-184, D-174 (owner-approved as to the route), D-179 (owner),
D-177 (owner), D-185 (owner), D-181, D-157. v1.0 changes no data of levels
0–4, so its protocol has three parts: the criteria of the wide family on
fresh pre-registered worlds (W1–W5), the D-071 criterion at its decided
size, and a checklist of the deliverables (X1–X14). The overview's two
acceptance clauses are X10 (an external participant submits without help)
and X11 (generation of the whole suite is reproduced in CI). Invariant 9
holds throughout: no threshold, criterion or world list of this section is
changed after its run.

#### 14.14.1 Pre-registered worlds

| `dgp_seed` | Criteria | Registered (before any world of the range exists) | Generated by |
| --- | --- | --- | --- |
| 4000–4019 | W2 | the registration entry of D-174: the commit of the final wide constants, the candidate levels (`WIDE_LEVELS`), the criteria W2–W5 and their consequences | `tests/test_acceptance_wide.py` only |
| 10000–10999 | W3, W5 | the same entry | `tests/test_acceptance_wide.py` and `benchmarks/family_risk.py confirm` (worlds only: `build_world`, `lambda_true` on one common sample, §14.3; no claims) |
| 5000–5019 | the D-071 criterion (§10.10, D-179) | D-179 itself | `tests/test_acceptance.py` only |
| 1000–1019, 2000–2019, 3000–3019 | the criteria of §9, §10.10, §12.12 and §13.12, unchanged, with the D-071 criterion at 1 000 000 policies on 1000–1019 | D-023, D-090, D-129 | their acceptance modules, re-run by gate G4 (§14.13) |

- **Order** (D-174 step 5; D-179). The registration entry of D-174 is
  committed before any world of 4000–4019 or 10000–10999 is generated; W2,
  W3 and W5 are then run once and their results committed as measured.
  D-179 and the two tests of the D-071 criterion are committed before any
  world of 5000–5019 exists and before world 1015 is run at 1 000 000
  policies; the criterion is then run once and its results committed as
  measured.
- **The D-071 criterion** (§10.10 as amended by D-179). In each world $d$
  of 1000–1019 (`test_level_0_severity_wald_p_value_at_least_0001_in_every_world`)
  and of 5000–5019
  (`test_level_0_severity_wald_p_value_at_least_0001_in_every_fresh_world`):
  `make_task(0, n_policies=1_000_000, dgp_seed=d, seed=d)`, the training
  part of `split("random", test_size=0.2)` (800 000 policies), a
  `GammaGLM()` fitted on it and `coefficient_recovery(task, gamma,
  target="severity")`; criterion: robust joint Wald p ≥ 0.001 in every
  world. Constants of `tests/test_acceptance.py`:
  `SEVERITY_RECOVERY_N_POLICIES = 1_000_000`, `FRESH_SEVERITY_WORLDS =
  tuple(range(5000, 5020))`, `LEVEL_0_MIN_SEVERITY_WALD_P = 0.001`. The
  result of world 1015 is accepted whatever it is (its 1 000 000-policy
  portfolio contains its 200 000 policies, so it is not an independent
  draw); the worlds 5000–5019 are the independent check. A failure in any
  world is reported as a failed criterion and investigated in the
  generator or the estimator; the threshold, the size and both world lists
  do not change again. Both tests are marked `slow` and run with `pytest
  --runslow`, so gate G4 runs them.
- **The earlier ranges.** 1000–1019, 2000–2019 and 3000–3019 gain no
  criterion except the D-071 size. Gate G4 re-runs their modules unchanged
  on the release commit, in the weekly jobs of §14.13.3: `slow` (`pytest
  --runslow`: §9 and §10.10), `v03` (`pytest --runslow --runv03 --rundrift
  -m v03_acceptance`: §12.12, the drift criterion included) and `v04`
  (`pytest --runslow --runv04 -m v04_acceptance`: §13.12).
- **Refusal elsewhere.** `benchmarks/score_table.py`,
  `benchmarks/learning_curves.py`, `benchmarks/drift_table.py` and
  `benchmarks/realism.py` refuse a `dgp_seed` or a `seed` in 4000–4019,
  5000–5019 or 10000–10999 before anything is computed (a `ValueError`
  whose message names the three ranges and D-157; exit status 2), with no
  protocol mode. `benchmarks/level4_tuning.py` accepts `dgp_seed` and
  `seed` in 0–99 only, `benchmarks/wide_tuning.py` in 0–99, and in 0–199
  for its command `margin` (§14.3.8, §14.2.11 step 1e).
  `benchmarks/family_risk.py` refuses every acceptance range (1000–1019,
  2000–2019, 3000–3019, 4000–4019, 5000–5019) and builds the worlds
  10000–10999 only in its command `confirm` (W3, W5), after the
  registration entry of D-174; the dictionary of the reference row
  `family-dictionary` comes from the tuning worlds 20–99 (§14.3.5). The property
  tests never draw these values (`ACCEPTANCE_SEEDS` of
  `tests/test_properties.py`).

#### 14.14.2 Criteria of the wide family

A level is a **candidate** if it passes every level criterion and the
realism checks R1–R3 on the tuning worlds after at most two tuning passes
(D-174 steps 1–4, §14.2); the candidates are recorded in the registration
entry. A candidate **qualifies** if it passes W2 and W5. A qualifying level
is in `WIDE_LEVELS`, and its suite cells have the overrides
`{"world_structure": "wide"}`; every other level refuses `"wide"`
(`ValueError`, §14.2) and its cells have `{}`. `L4` and `L4T` share the
decision of level 4 (§14.4).

| # | Criterion | Worlds | Consequence of failure, fixed in advance |
| --- | --- | --- | --- |
| W1 | The data under `"narrow"` equal those of v0.4: `tests/test_frozen.py` green against `tests/golden/frozen_major_1.json`, and every file of `tests/golden/data` unchanged in git | the golden cells | the stage does not close |
| W2 | At each candidate level, every criterion of its level in the table below, under `"wide"` | 4000–4019 (single-world checks: 4000) | the level does not qualify; nothing is retuned |
| W3 | R-FR1: $\text{FR1}_{L,s} \le S_\text{ref}(L, s) - 0.08$, by leave-one-out over $N_\text{w} = 1000$ worlds (standard error about 0.0025 *(prov.)*), at each level 0–4, $s$ the structure its cells use (§14.3.4) | 10000–10999 | the cells of the level carry `family-informative` |
| W4 | R-FR2: $\text{FR2}_L \le -0.02$ per cell, on the 8 open tasks of the cell, from the reference row `family-dictionary` and the fitted baseline rows of §14.3.4 (three at levels 0–2, four at levels 3–4; D-173) | open tasks of `suite-2027.1` | the cell carries `family-informative` (expected at levels 2–4 *(prov.)*) |
| W5 | No `WorldError` in `build_world(resolve_knobs(L, {"world_structure": "wide"}), d)` for any $d$ at any candidate level $L$ | 10000–10999 | the level does not qualify |

W1 admits one exception (D-177): if gate G2 finds a platform difference
in a snapshot of v0.1–v0.4, the repair is in the numerics of the
generator, the snapshot and the frozen manifest are regenerated, and the
change is logged in `CHANGELOG.md` as the last data change before the
freeze.

**W2, the criteria per level.** Each criterion keeps the data, models,
thresholds and implementation of its section, with three substitutions:
`{"world_structure": "wide"}` is added to the overrides of every
`make_task` call, next to those the criterion already uses (the drift
settings of §12.12, the twin of §13.12); the world list 1000–1019,
2000–2019 or 3000–3019 becomes 4000–4019; a single world 1000, 2000 or 3000
becomes 4000. `seed` = `dgp_seed` throughout. The unchanged-data checks
(§10.10 "Frequency unchanged", §12.12 "Unchanged data", §13.12 A1 and A2)
belong to W1 and the fast suite, not to W2. The registration entry of
D-174 repeats this table for the candidate levels.

| Level (cells) | Criteria under `"wide"` |
| --- | --- |
| 0 (`L0`) | §9 level 0: linear ceiling ≥ 1 − 10⁻⁶, `PoissonGLM` Score ≥ 0.95, Wald p ≥ 0.001; §10.10 severity coefficients on 1 000 000 policies (D-179), robust joint Wald p ≥ 0.001; §9 frequency within ±2 % and §10.10 mean severity within ±5 % in its three settings (1 000 000 policies, world 4000); the drift criterion of §12.12 at level 0; the `Null` and `Oracle` checks of §9 and §10.10 |
| 1 (`L1`) | §9 level 1: additive ceiling ≥ 0.98, additive − linear ≥ 0.08; frequency and mean severity (world 4000); drift at level 1; `Null` and `Oracle` checks |
| 2 (`L2`) | §9 level 2: 1 − additive ≥ 0.08; frequency and mean severity (world 4000); drift at level 2; `Null` and `Oracle` checks |
| 3 (`L3`) | §12.12: L3.1 and L3.2 in at least 18 of 20 worlds, L3.3 in every world, frequency at level 3 (world 4000); drift at level 3 |
| 4 (`L4`, `L4T`) | §13.12: L4.1, L4.2 (at least 18 of 20 worlds), L4.3 (a)–(d), the frequency check at level 4 (world 4000), with A3 as the check of the protocol; L4.1, A3 and L4.3 (c) on both split kinds, which covers the cell `L4T` |

**No-go** (D-174 step 4, owner-approved). If levels 0 and 2 do not both
qualify, the knob `world_structure` and card schema 5 are removed before
`1.0.0rc1`, every cell is narrow, and the outcome "tracks only" is recorded
in X3; the marks are then decided by R-FR1 and R-FR2 on the narrow
family (§14.3).

**After acceptance** (D-174 step 7). Golden snapshots of the wide family
are written for the qualifying levels only. The mark of each cell is
written once into `leaderboard/rules/suite-2027.1.json`, key
`cells.<label>.family_informative` (true when W3 fails for its level or W4
for the cell), before the leaderboard opens (D-170). No constant of D-172
is tuned to FR1 or FR2 (D-173).

**Implementation.**

- `tests/test_acceptance_wide.py` holds W2, W3 and W5 exactly as
  registered. Every test is marked `slow` and `wide` and is skipped unless
  both `--runslow` and `--runwide` are given (`tests/conftest.py`, the
  pattern of D-124), so a routine `pytest --runslow` never generates the
  worlds 4000–4019 or 10000–10999; `pytest --runslow --runwide -m wide`
  runs the protocol. On failure each test prints the per-world table of its
  level (the criterion value, the margin, the world).
- W4 is computed by `leaderboard/baselines/run.py`, which calls
  `benchmarks/family_risk.py` for the rows `family-prior` and
  `family-dictionary` (D-170, D-182).
- W1 is in the fast suite (`tests/test_frozen.py`, the golden tests).
- **Runtime** *(prov.)*, from the v0.3 and v0.4 measurements on the narrow
  family: W2 about 1.5 h (the §12.12 level-3 table 4.5 min and drift
  26 min, the §13.12 module 16 min, levels 0–2 a few minutes), peak
  resident set about 6 GB; W3 and W5 about 1 h (1 000 world builds per
  level at 0.2–0.8 s, one evaluation of λ each). The D-071 criterion: 40
  worlds of 1 000 000 policies at level 0, about 2 min.

#### 14.14.3 Checklist

| # | Criterion | Who | Needed for |
| --- | --- | --- | --- |
| X1 | Fast suite green: `ruff check .`, `ruff format --check .`, `mypy`, `pytest --cov` with coverage ≥ 90 %, including the API, deprecation, documentation, paper, release-file, workflow, hygiene and frozen-manifest tests | lead, local | `1.0.0rc1` |
| X2 | Default path frozen: W1 | lead, local | `1.0.0rc1` |
| X3 | Wide family: W2, W3 and W5 run once after the registration entry of D-174 and reported, or the no-go outcome recorded | lead, local | `1.0.0rc1` |
| X4 | Suite: the derivation vectors (`tests/suite/vectors.json`, §14.5); `suite-tiny` and `suite-practice` build, verify and round-trip, their hidden tasks with `sample_streams` `"hmac-sha256-v1"`; for every open task of `suite-tiny`, `load_part` equals the corresponding part of `open_task(t).split(kind, test_size)` under `Dataset.__eq__`; the open half of `suite-2027.1` builds and equals the committed open manifest; a task rebuilt with another `dgp_seed` raises `SuiteMismatch("exact")` | lead, local | `1.0.0rc1` |
| X5 | `python -m leaderboard.rehearsal` with `LocalForge` and the practice key: build, verify, fit, pack, check, validate, reserve, score, record, site; and the hostile cases (25 stale pull requests, an unreadable head, a deleted fork) | lead, local | `1.0.0rc1` |
| X6 | Baseline results on the 48 open tasks: the seven reference rows of D-170, the class ceilings, the standard deviation of paired differences per pair of baselines (D-182); W4 from these rows; the marks written (§14.14.2) | lead, local | `1.0.0rc1` |
| X7 | Release rehearsal: `uv build`, `twine check --strict`, `tools/release_check.py`, wheel smoke test (check L4); `mkdocs build --strict` (check L5); the API snapshot `tests/api/public_api.json` | lead, local | `1.0.0rc1` |
| X8 | Local reproducibility L1–L3 (§14.13): lower bounds; numpy 2.2, 2.3 and 2.4; x86-64 under Rosetta 2 | lead, local | `1.0.0rc1` |
| X9 | Actions runs (the owner repairs billing, D-185); gates G1–G4 and G6 green on runners on the release commit | owner (step 1); CI | `1.0.0` |
| X10 | Practice round in public, after the repository becomes public at rc1: an outside person submits to the practice leaderboard using only the documentation; no maintainer answers a question; what the person had to ask is recorded | owner (steps 8, 14); lead records | `1.0.0` |
| X11 | Gate G5 on the release commit X+1: the open half on three systems at both numpy ends, compared by column digest; the hidden half in verify mode | CI; owner starts (step 21) | `1.0.0` |
| X12 | The D-071 criterion as decided on 2026-12-17 has been run on 1000–1019 and 5000–5019 at 1 000 000 policies and its result reported, pass or fail (gate G7) | lead, local | `1.0.0` |
| X13 | Tag `v1.0.0`, PyPI, suite release `suite-2027.1` published, reference entries scored, leaderboard switched on | owner (steps 17–25) | `1.0.0` |
| X14 | Preprint read by the owner; not a condition of the tag | owner (step 26) | none |

`1.0.0rc1` needs X1–X8. `1.0.0` needs X9–X13. X12 is local and is run
before rc1 (D-179), so the rc1 report already gives its result.

#### 14.14.4 Reporting

- The stage report (the text of the pull request `stage/v1.0` → `main`)
  gives X1–X8 and X12 with their evidence (command, commit, run time, peak
  memory, tables) and lists X9–X11, X13 and X14 with their state: done in
  CI, with the run links, or pending, with the runbook step of each.
- No clause that needs a runner or the owner is replaced by a local
  stand-in. Until Actions runs, every report says "verified locally
  (L1–L5); CI pending" (D-185). rc1 is reported as "accepted locally;
  X9–X11 and X13 pending"; runs of G1–G4 and G6 that are already green on
  `stage/v1.0` are listed with their links, and X9 still needs them on the
  release commit.
- Results are written as measured, in the form of the "Results" of §13.12
  (date, commit, per-world tables with the median and the smallest margin
  with its world, run time, peak memory): W2 per candidate level, W3 per
  level and structure, W5 as counts, W4 per cell, and the resulting marks,
  in this section and in `docs/acceptance.md`; the FR1 and FR2 tables also
  in §14.3. The D-071 result (the Wald p of every world of 1000–1019 and
  5000–5019, world 1015 named) is written in §10.10, pass or fail, and its
  status in §14.12.
- The run links of every gate are written into
  `docs/release-records/<version>.md` (D-181).
- The tables required by the overview's stage report (the Scores of the
  baselines and the class ceilings by level) come from X6; learning curves
  on suite cells are not produced in this stage (D-182).
- No threshold of X1–X14 or of W1–W5 is changed after its run.
