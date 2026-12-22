---
title: "Working title, set by the owner: a pricing benchmark with known truth, oracle-relative Scores and hidden worlds"
author:
  - "Authors: to be filled by the owner"
date: "Draft of 2026-12-17, not published"
abstract: |
  Pricing models for non-life insurance are compared on a few public portfolios on which the
  true expected claim frequency of a policy is unknown, so the distance of a model from the best
  possible prediction cannot be measured. We describe insbench, a generator of synthetic motor
  portfolios in which the true expected frequency, mean severity and pure premium of every policy
  are known, and the benchmark built on it. A model is scored by its expected excess deviance over
  the oracle, relative to that of the best constant prediction; the deviances used are Bregman
  divergences, so this Score carries no noise from the simulated claims. Class ceilings, the
  Scores of the Kullback-Leibler projections of the truth on a linear and on an additive model
  class, define five levels of difficulty by what a class cannot reach rather than by which model
  wins; the criteria of every level are checked on acceptance worlds that are never used for
  tuning and whose ranges were registered before the worlds were first generated. Stage v1.0
  freezes the generator and adds statistics that measure
  what knowledge of the generator family alone predicts, a task suite of six cells with 48 open
  and 72 hidden tasks whose seeds derive from a secret key, and the rules and pipeline of a
  leaderboard that accepts predictions by pull request. A wider structural family was tried under
  a rule fixed in advance, failed it and was not adopted; the numbers are reported. This draft
  describes the design; its
  results sections name the generated tables that will fill them.
bibliography: references.bib
link-citations: true
---

::: {.draft-notice}
**Draft, not published.** This is a working draft kept in the project repository (decision
D-180). Authorship, venue and publication are the owner's decisions. A decimal number in the
text is either a constant of the specification or a measurement recorded in the specification
(`docs/spec.md`) or the decision log (`docs/decisions.md`), marked with its source; a table that
a later run will produce is marked as pending. References of the form "specification §n" and
"D-nnn" point to those two files.
:::

# Introduction

Public policy-level insurance data are scarce and old. The comparisons that the actuarial
literature makes between generalised linear models, additive models, gradient boosting and neural
networks rest on a handful of portfolios, the French motor third-party liability data freMTPL2
among them [@noll2018case; @henckaerts2021boosting; @holvoet2025neural]. On such data the true
expected claim frequency of a policy is unknown. An observed test deviance mixes the error of the
model with the Poisson noise of the claims, so it cannot say how far a model is from the best
possible prediction, nor whether a gap between two models comes from their classes or from the
sample.

A generator that knows the truth can measure that distance. Benchmarks whose truth is known to the
organisers and hidden from the participants exist in causal inference
[@dorie2019automated; @hahn2019acic; @thal2023causal], and their best-known weakness is equally
well documented: a family of simulated worlds favours the methods that match its structure
[@curth2021doing]. A pricing benchmark of this kind therefore has to say which structure each of
its worlds contains, measure how much knowledge of the generator itself is worth, and keep some
worlds out of reach of the people who tune their methods on the others.

This draft describes insbench, built in five stages (v0.1 to v0.4 and the freeze of v1.0), and
the benchmark built on it. Its contributions are:

1. a generator of motor portfolios (features along a fixed directed acyclic graph, claim counts,
   claim amounts, calendar time, high-cardinality features and data defects) whose truth is exact
   under every setting of its knobs (Section 3);
2. an oracle-relative Score without claim noise and class ceilings that define a level by what a
   model class cannot reach (Section 4);
3. five levels whose criteria were fixed before their acceptance worlds were generated, with the
   record of the one criterion that failed and of how it was decided (Section 5);
4. two statistics of family risk that are reported, not tuned away, and the record of a wider
   structural family that was tried and not adopted (Section 6);
5. a frozen task suite whose hidden worlds derive from a secret key, and the rules of a
   leaderboard in which the precision of the published numbers, the fields returned and the
   number of submissions are treated as security parameters (Sections 7 and 8).

At the time of writing stage v1.0 is in progress. The stage delivers the
definition of the suite, its open half and the baseline results on the open tasks; the hidden half
of the suite, the release and the opening of the leaderboard are steps that only the owner takes
(Section 12).

# Related work

**Benchmarks with simulated, hidden truth.** The 2016 Atlantic Causal Inference Conference
competition generated outcomes on real covariates, with the organisers who created the data
distinct from the participants who submitted methods [@dorie2019automated]; the 2017 and 2022
editions documented their data generating processes and lessons [@hahn2019acic; @thal2023causal],
and a benchmarking framework with simulated outcomes on real covariates and automatic evaluation
was proposed for the same field [@shimoni2018benchmarking]. insbench takes this design to
pricing. Its generator is part of the package rather than withheld, and it adds class ceilings,
so that a result can be read against what a model class could reach at all.

**The critique of simulated benchmarks.** @curth2021doing show that the characteristics of
benchmark datasets can favour some algorithms over others when the assumptions of the data
generating mechanism and their interplay with the baselines are not discussed. Models that are
themselves learned across millions of synthetic datasets [@hollmann2025tabpfn] sharpen the
point: a public generator can become a training prior. Our answer has three parts: the ceilings
state the structure of every level (Section 4), the family-risk statistics measure what the family
alone predicts (Section 6), and a ranking on insbench is described as a ranking on its family
(Section 11).

**Competitions with withheld truth.** The forecasting competitions M4 and M5 scored the
submitted forecasts on a horizon that the participants did not see
[@makridakis2020m4; @makridakis2022m5], and @makridakis2018objectivity discuss objectivity,
reproducibility and replicability in forecasting research. The suite of Section 7 follows the
pattern of a withheld truth: open and hidden tasks, a fixed definition and a planned retirement
that reveals the hidden seeds.

**Adaptive overfitting.** Leaderboards that return scores on a fixed holdout invite adaptation to
it. @blum2015ladder note that the usual defences were heuristics, limiting the precision of the
returned scores and the rate of re-submission, and propose a mechanism with guarantees;
@dwork2015reusable and @dwork2015generalization give a method for reusing a holdout set
adaptively. A meta-analysis of over one hundred Kaggle competitions found little evidence of
substantial overfitting [@roelofs2019metaanalysis]. The setting of Section 8 differs in one way
that matters: the Score of insbench has no noise from the claims, so every returned digit is
information about the hidden truth, and an argument from the sampling noise of the holdout does
not bound what a participant learns.

**Tabular benchmarks on real data.** Benchmark suites of real tabular datasets compare model
families without a known truth [@grinsztajn2022tree; @mcelfresh2023neural]; TabArena is a
continuously maintained "living" benchmark with a public leaderboard [@erickson2025tabarena], the
opposite design choice to a frozen suite.

**Actuarial modelling and evaluation.** Case studies on freMTPL2 [@noll2018case;
@schelldorfer2019nesting] and the textbook of @wuthrich2023statistical set the methods and the
deviance losses that the baselines of insbench follow. Benchmark studies on real portfolios
compare generalised linear models, boosted trees and neural networks
[@henckaerts2021boosting; @holvoet2025neural]. Recent work evaluates newer architectures for
pricing: a tabular foundation model against a GLM and gradient boosting on two public motor
liability datasets [@deprez2026tabpfn], and a compact recursive network for tabular insurance
data [@padayachy2026tabtrm]. On the choice of
metric, @wuthrich2023gini discusses model selection with Gini indices under auto-calibration and
@denuit2021autocalibration autocalibration and Tweedie-dominance; insbench reports the Gini index
only as a ratio to the oracle's and next to calibration (Section 4).

**Simulators and synthetic insurance data.** The reserving side has simulators with known truth
[@gabrielli2018simulation; @avanzi2021synthetic]. Generative models that imitate a real
portfolio [@kuo2019generative; @cote2020synthesizing; @so2021telematics] pursue a different aim:
imitation without an oracle. Two Python packages offer synthetic insurance data: one ships fixed
datasets with known data generating processes [@insurancedatasets2026], the other fits a vine
copula to a user's portfolio and samples from it [@insurancesynthetic2026]. We are not aware of a
pricing benchmark that combines a family of generated worlds with difficulty levels, an
oracle-relative metric, hidden worlds and a leaderboard; our search was not systematic.

# The generator with known truth

The generator is specified in full in the specification (§1 to §14); this section gives its
structure.

**Worlds, portfolios and tasks.** A *world* is fixed by a level, its knobs and an integer
`dgp_seed`; it holds the functions that map features to the true frequency and severity. A
*portfolio* is a sample of policies drawn by an integer `seed`. A *task* is a world with a
portfolio, its claims and its splits. All randomness comes from named streams: world streams are
fed by `dgp_seed` and sample streams by `seed`, each stream draws once per quantity, and every
quantity that may grow later has a stream of its own, so a task with fewer policies is a prefix of
a task with more (specification §2).

**Features and exposure.** Ten rating features follow a directed acyclic graph that is the same
in every world: driver age, licence years, bonus-malus, vehicle age, power and brand, fuel, region,
density and area, with five couplings to a parent whose strength is a knob. Features are sampled
sequentially along this graph of conditional distributions. No copula is fitted to data; one
conditional, the postcode given region and density, is defined through a Gaussian latent variable
shared with the density (specification §12.5, D-095). Higher levels add noise features, vehicle
models nested in brands and postcodes nested in regions with a spatially correlated effect.
Exposure is drawn independently of the features.

**True frequency.** The linear predictor is a weighted sum of standardised components: `lin`
(linear effects of transformed numeric features and one-hot effects), `nonlin` (shape-constrained
smooth main effects, monotone or U-shaped, and step functions), `inter` (pairwise products,
residualised on the additive functions of their own features), and from v0.3 the vehicle-model and
postcode effects. With $\eta$ that sum and $\tilde\eta = \eta / \operatorname{sd}_R(\eta)$ on a
reference sample $R$ of 200 000 policies drawn from the world,
$$
\log \lambda_i = \beta_0 + s\, \tilde\eta_i ,
$$
where $s$ is the standard deviation of $\log\lambda$ on $R$ and $\beta_0$ sets the
exposure-weighted mean of $\lambda$ on $R$ to the target frequency (specification §5). Claim
counts are $N_i \sim \text{Poisson}(e_i \lambda_i \Theta_i)$ with a gamma frailty $\Theta_i$ of
mean one; the oracle is $\lambda_i$, not $\lambda_i \Theta_i$, because the features carry no
information on $\Theta_i$.

**Severity and pure premium.** The true mean severity $\mu_i$ is built like the frequency, from
world streams of its own and with the direction of density reversed; the claim amounts have a
gamma or lognormal body, an optional Pareto tail and a dependence on the frailty, and the pure
premium is $\lambda_i \mu_i$ (specification §10).

**Time.** Start dates and claim dates are always generated and kept outside the features. Under
covariate drift, concept drift or claims inflation, the true frequency and severity of a policy are
averages over its period (specification §12.8), so the truth stays exact when the world changes
with the calendar, and an out-of-time split tests extrapolation in time.

**Defects.** From v0.4 the data a model sees may carry missing values, input errors, duplicate
records and exposure artefacts. They form an observation layer after the claims: the observed
records are derived from the clean features, the clean day counts and the start days by streams of
their own, while the truth, the claims and every evaluation use the clean values of each policy
(specification §13).

**What stays exact.** Under every knob setting the truth of a policy is a deterministic function
of the world and of the policy's clean features, start date and exposure, and every task carries
it (`lambda_true`, `mu_true`, `pp_true`): these are synthetic data for research, and the oracle is
part of the product.

# The oracle-relative Score and class ceilings

**Expected excess deviance.** For predicted frequencies $\hat\lambda_i$ and exposures $e_i$,
$$
\Delta_i = 2 e_i\, h(\lambda_i, \hat\lambda_i),
\qquad
h(y, \mu) = y \log\frac{y}{\mu} - y + \mu,
\qquad
\text{Excess}(\hat\lambda) = \frac{\sum_i \Delta_i}{\sum_i e_i} .
$$
$\Delta_i$ is the expected difference between the Poisson deviance of the prediction and that of
the oracle given the features, for any distribution of $N_i$ with mean $e_i\lambda_i$, the frailty
mixture included (specification §8.1). This holds because the Poisson deviance is a Bregman
divergence; Bregman functions are exactly the scoring functions that are consistent for the mean
[@gneiting2011making]. Severity and pure premium are scored by the Tweedie deviances of power 2
and $p$, with weights $e_i\lambda_i$ and $e_i$; the expected excess observed deviance is again the
deviance with the truth in place of the observation (specification §10.7). Excess is therefore a
property of the prediction and the truth alone, with no noise from the simulated claims.

**Score.** With $c^*$ the best constant prediction,
$$
\text{Score} = 1 - \frac{\text{Excess}(\hat\lambda)}{\text{Excess}(c^*)} ,
$$
which is 1 for the oracle, 0 for the best constant, and unbounded below (specification §8.2). The
Score depends on the sample size, the frequency and the strength of the signal, so Scores are not
comparable across levels, sample sizes or targets. Between training draws at 200 000 policies the
Score of a model has a standard deviation of about
[0.01]{.measured src="spec:9"} (specification §9).

**Class ceilings.** The ceiling of a model class $C$ on a dataset $D$ is the largest Score that a
member of $C$ reaches on $D$,
$$
\text{Ceiling}_D(C) = 1 - \frac{\min_{f \in C} \text{Excess}_D(f)}{\text{Excess}_D(c^*)} ,
$$
and the minimiser is the Kullback-Leibler projection of the truth on the class, which exists and
is unique (specification §8.7). Two classes are computed: *linear*, log-linear in the design of
the generalised linear baseline, and *additive*, with an indicator of every value of each integer
feature, a spline of log density and one-hot categorical effects. The difference additive minus
linear is the share of the attainable Score that needs non-linear main effects; one minus additive
is the share that only interactions carry. A ceiling is an in-sample optimum and therefore
optimistic on small test parts, and a model outside the class, such as a tree ensemble, may exceed
it.

**Diagnostics.** The evaluation report also gives the observed deviances, the Gini index of the
prediction with its ratio to that of the oracle, and calibration by deciles. Following the
discussion of Gini indices under auto-calibration [@wuthrich2023gini;
@denuit2021autocalibration], the Gini index is reported only as a ratio and next to calibration;
the Score is the only number that ranks.

# Levels 0-4 and their pre-registered criteria

A level adds one kind of structure to the truth and is defined by criteria on class ceilings, not
by which model scores best (specification §7, D-057):

| Level | Name | Structure that the level adds |
| --- | --- | --- |
| 0 | `glm` | log-linear truth: a Poisson GLM on the linear design is correctly specified |
| 1 | `smooth` | smooth monotone and U-shaped main effects that the linear design cannot follow; additive |
| 2 | `interactions` | pairwise interactions that no additive model represents, step functions, noise features |
| 3 | `geography` | hundreds of vehicle models and postcodes with spatially correlated risk |
| 4 | `real_life` | level 3 with a heavy severity tail, moderate drift and data defects |

The knob values of each level are produced by `insbench.list_levels()` and will be printed as a
generated table:

<!-- table: levels | producer: PAPER | source: insbench.list_levels() -->
Pending: the knob table of the five levels, generated by package PAPER from
`insbench.list_levels()` in the final wave.
<!-- end table: levels -->

**Criteria.** At level 0 the linear ceiling is one up to rounding, the GLM reaches a Score of at
least [0.95]{.fixed src="spec:9"}, and its coefficients are recovered (a robust joint Wald test
with $p \ge$ [0.001]{.fixed src="spec:9"}). At level 1 the additive ceiling is at least
[0.98]{.fixed src="spec:9"} and additive minus linear at least
[0.08]{.fixed src="spec:9"}; at level 2 one minus additive is at least
[0.08]{.fixed src="spec:9"} (specification §9). Levels 3 and 4 have criteria of their own on the
shares of the high-cardinality effects, on drift and on the cost of defects (specification §12.12
and §13.12). The baselines are fitted and reported at every level; the ranking among them is a
result, not a criterion.

**Tuning and acceptance worlds.** Presets are tuned on the worlds `dgp_seed` 0-99. The criteria of
each stage are checked on acceptance worlds that are never used for tuning and whose ranges were
recorded in the decision log before any of them was generated: 1000-1019 for v0.1 and v0.2
(D-023), and the fresh worlds 2000-2019 for v0.3 and 3000-3019 for v0.4 (D-090, D-129). No
threshold is changed after its run. One criterion was changed in another way after it had
failed, in its sample size; that record follows.

**A criterion that failed.** At level 0 the severity coefficients of a gamma GLM must be
recovered with a robust joint Wald $p \ge$ [0.001]{.fixed src="spec:10.10"}. In the acceptance of
v0.2 this failed in world 1015 at 200 000 policies, with $p =$
[1.06e-4]{.measured src="decisions:D-179"}, and the failure stayed on record through two further
stages. The owner decided it on 2026-12-17 (D-179): the criterion runs on 1 000 000 policies, a
size argued from the tuning worlds alone, and in addition on twenty fresh level-0 worlds,
5000-5019, registered with the test before any of them existed and before world 1015 was run at
the new size. In the one run that followed, the criterion held in
[20 of 20]{.measured src="decisions:D-179"} acceptance worlds, with the smallest $p$
[0.0453]{.measured src="decisions:D-179"} and $p =$ [0.331]{.measured src="decisions:D-179"} in
world 1015, and in [20 of 20]{.measured src="decisions:D-179"} fresh worlds, with the smallest
$p$ [0.0645]{.measured src="decisions:D-179"}. Because the decision was taken after the failure,
the fresh worlds, not world 1015, are the independent check.

The acceptance results of v0.1 to v0.4 will be quoted from the specification in one table:

<!-- table: acceptance | producer: PAPER | source: docs/spec.md §9, §10.10, §12.12, §13.12 -->
Pending: the acceptance criteria of v0.1 to v0.4 and their recorded results, quoted by package
PAPER from the specification.
<!-- end table: acceptance -->

# Measuring family risk and trying a wider family

Every world of a level shares one skeleton: the same features, the same component types, the same
directions of the main effects. A reader of the generator code can build any number of worlds of a
level and learn from them. Stage v1.0 measures what that is worth. It also tried a wider family of
worlds, in which such knowledge should be worth less, and did not adopt it.

**Family risk.** Two statistics measure what knowledge of the family is worth on a task
(specification §14.3, D-173). FR1 is the mean Score, floored at zero, of a zero-data family
prior: for each world, the exponential of the mean of $\log\lambda$ over the other worlds of the
family, rescaled to the world's own total, which uses no training data at all. FR2 is the mean
floored Score of a pair-conditional dictionary model, fitted on the task's training data but with
pair terms learned from other worlds, minus $S_\text{ref}$, the best mean floored Score of the
fitted baselines on the same tasks. A cell carries the mark `family-informative` when FR1 is above
$S_\text{ref}$ minus [0.08]{.fixed src="spec:14.3.4"}, or FR2 is above
[-0.02]{.fixed src="spec:14.3.4"}. The mark is shown on the leaderboard and changes no Score, rank
or rule. Both margins are fixed by D-173, and no constant was tuned to FR1 or FR2.

On the tuning worlds FR1 is
[0.9144]{.measured src="spec:14.3.7"},
[0.9541]{.measured src="spec:14.3.7"},
[0.7329]{.measured src="spec:14.3.7"},
[0.6202]{.measured src="spec:14.3.7"}
and [0.6380]{.measured src="spec:14.3.7"}
at levels 0 to 4, against the limits
[0.9086]{.measured src="spec:14.3.7"},
[0.8986]{.measured src="spec:14.3.7"},
[0.8107]{.measured src="spec:14.3.7"},
[0.6755]{.measured src="spec:14.3.7"}
and [0.5797]{.measured src="spec:14.3.7"}.
The rule on FR1 fails there at levels 0, 1 and 4 and holds at levels 2 and 3. These values decide
no mark. The marks come from a confirmation run on the family worlds 10000-10999 and from the
open tasks of the suite, and neither has been run. FR2 has been measured on the wider family only.

**A wider family that was not adopted.** Behind an optional knob a world also drew its structure:
which features act, which of six monotone shape families each smooth effect follows, the shape of
the driver-age valley, and which of 35 feature pairs interact. The default stayed the family of
v0.1 to v0.4, unchanged bit for bit. The protocol was fixed before the first run (D-174). The
constants could be tuned in at most two passes on the tuning worlds. Realism checks bounded the
relativities and the largest frequency by those of the existing family and required a minimum
effect of driver age and bonus-malus. Every level had to meet its own criteria as well. The
no-go rule, approved by the owner, said that the knob is dropped if levels 0 and 2 do not both
pass. In the first pass the relativities were too large at every level. The second pass used
narrower constants. Level 2 then met every check, but at level 0 the loss of Score under drift
was only [3.82]{.measured src="spec:14.2"} standard deviations of the sampling noise in one of twenty
worlds, where four were required. The rule applied and the knob was dropped (D-217,
specification §14.2). Section 9 gives the numbers.

# The suite with hidden worlds

**Composition.** The suite `suite-2027.1` has six cells: one per level with a random split, and a
second cell of level 4 with an out-of-time split. Each cell has 20 worlds, 8 open and 12 hidden, so
the suite has 48 open and 72 hidden tasks. Each task has 200 000 policies, a test part of 40 000
policies and three targets (frequency, severity, pure premium). One task is one world, one sample
and one split; no seed occurs in two tasks (specification §14.4, D-158). An open task publishes its
seeds, its truth and its test labels, and it is reproduced by one public call to `make_task`. Two
practice suites with one open and one hidden task per cell use a public practice key.

**Hidden seeds.** Every hidden seed derives from one 256-bit master key $K$ per suite through
HMAC-SHA-256 [@krawczyk1997hmac], bound to a recorded descriptor of the task (level, size, split,
the names and hash of the knobs, the version of the generator). With
$F(\kappa, f_1, \dots, f_k)$ the HMAC of the fields joined by a separator, the task key is
$T = F(K, \texttt{insbench.suite.v1}, \texttt{task}, \text{suite}, \text{task}, h)$ with $h$ the
hash of the descriptor, and `dgp_seed` and `seed` are the first 128 bits of further derivations
from $T$ (specification §14.5, D-159). An operator error that changes the descriptor gives
unrelated seeds, never a related task, and a check of the descriptor catches it.

**Sample secrecy.** For a hidden task the sample streams take their entropy from an HMAC of the
seed and the stream key instead of the seed itself, the policy identifiers are relabelled by a
secret permutation, and the claim identifiers are renumbered within each published file
(specification §14.5, D-160). The test part of a hidden task publishes the features, the recorded
exposure and the start date of each policy, and nothing else.

**What a participant can learn from the files.** The specification lists, for an attacker with the
source code, every published file and unlimited computation short of breaking HMAC-SHA-256, what
each published item gives (specification §14.5.8). Three residual channels remain and are stated:
the order of ties on the boundary day of the out-of-time split, the raw exposure streams at level 4,
and ratios of claim amounts. Under that assumption on HMAC-SHA-256, the key, the task keys, the
seeds, the test claims and the truth of a test policy are not derived from the published files;
the protection of the truth against adaptive submissions is the subject of Section 8.

**Truth custody.** No truth file of a hidden task is stored. The scoring job regenerates each
hidden task from the key in a hash-pinned environment and scores only if world-dependent column
digests of the regenerated files equal the committed manifest; otherwise nothing is scored
(D-162, D-163). A digest compares floating-point columns at a relative tolerance of
[1e-10]{.fixed src="decisions:D-161"}, so the check does not depend on the bytes of a compressed
file.

**Retirement.** A key belongs to one suite. At a planned retirement the task keys, never the master
key, are revealed; anyone can check them against the per-task commitments of the manifest and
rebuild the hidden tasks without the key (D-165).

# The leaderboard and its rules

**Submissions.** A submission is a pull request that adds one metadata file and one float32 array
per task and target, aligned by position with the published test file; the pull request is never
merged, no participant code runs, and a validation workflow without secrets checks the files before
any scoring (specification §14.7, D-166). The submitter releases the prediction files under
`CC0-1.0`. The rules `2027.1-r1` are the owner's (D-167).

**The number per task and per cell.** Per task and target only the Score of Section 4 is computed,
with Tweedie power [1.5]{.fixed src="spec:14.8.1"} for the pure premium; no other field of the
evaluation report is computed or returned for a hidden task. Per cell the leaderboard publishes the
mean and the standard deviation over worlds of the Scores floored at zero, with the count of
floored worlds: for hidden cells to [0.01]{.fixed src="spec:14.8.2"}, for open cells to
[0.0001]{.fixed src="spec:14.8.2"} and with the unfloored Score of every world
(specification §14.8.2). A cell is entered whole. Rows are sorted
by the mean of the six hidden frequency cell means; the three targets are never combined into one
number.

**Probing.** Because the Score has no claim noise and is unbounded below, full-precision per-world
Scores would reveal the hidden truth: the number of test policies plus two submissions would give
the products $e_i\lambda_i$ of one world exactly (specification §14.8.7). The defences are the Score
as the only returned number, the floor at zero, whole cells, the published precision, and quotas on
scored submissions per account and per day; together they bound what a participant learns from the
table, and the rules page states the residual. By the provisional analysis of the specification,
choosing among many submissions gains about
[0.01 to 0.02]{.measured src="spec:14.8.7"} on a hidden cell mean, so differences of that size on
the table are not evidence. These figures come from one synthetic model and one fitted world and
will be re-measured with the fitted baselines on the open worlds before the rules page is final.

**Tracks.** An entry declares its track (specification §14.8.4, D-170). The *blind* track declares
that neither the generator code, nor data of other worlds, nor the truth of open tasks informed
the predictions; the *open* track has no condition; the *reference* track holds the seven
reference rows of the maintainers, among them the family prior and the family dictionary of
Section 6. Declarations are not verified, and the site says "declared track".

**Operation.** Scoring is unattended and runs in a workflow in which one step of one job sees the
key; results are recorded in a ledger authenticated with a key derived from the master key, and a
static site shows the tables (specification §14.9, D-168, D-169). The leaderboard is switched off
until the owner opens it (D-167).

# Results

The results below are produced by the packages of the stage and by the owner's release steps.
Each pending table is generated, and every number quoted from it in the text will be marked with
the table as its source. The numbers of the wider family are quoted from the specification.

## Baselines on the open tasks

<!-- table: base_open | producer: BASE | source: docs/results/suite-2027.1-open.md -->
Pending: the seven reference rows on the 48 open tasks, per cell the mean, the standard deviation
and the per-world Scores for the three targets, the class ceilings, and the standard deviation of
paired differences per pair of baselines, generated by package BASE (D-182).
<!-- end table: base_open -->

The standard deviation of paired differences fixes the resolution of a cell mean, which the design
estimated only provisionally (D-158).

## The wider family: a negative result

The table gives both statistics on the tuning worlds and what each level failed in the second
pass (specification §14.2 and §14.3.7).

| Level | FR1, adopted family | FR1, wider, pass 1 | FR1, wider, pass 2 | FR2, wider, pass 1 | FR2, wider, pass 2 | Failed or missing in pass 2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | [0.9144]{.measured src="spec:14.3.7"} | [0.7148]{.measured src="spec:14.3.7"} | [0.9357]{.measured src="spec:14.3.7"} | [-0.0629]{.measured src="spec:14.3.7"} | [-0.0587]{.measured src="spec:14.3.7"} | drift margin [3.82]{.measured src="spec:14.2"} noise sd in one world, limit 4 |
| 1 | [0.9541]{.measured src="spec:14.3.7"} | [0.8904]{.measured src="spec:14.3.7"} | [0.9210]{.measured src="spec:14.3.7"} | [-0.0360]{.measured src="spec:14.3.7"} | [-0.0351]{.measured src="spec:14.3.7"} | effect of bonus-malus large enough in a share [0.90]{.measured src="spec:14.2"} of the worlds, [95 %]{.fixed src="spec:14.2"} required; additive ceiling gain too small in two worlds |
| 2 | [0.7329]{.measured src="spec:14.3.7"} | [0.6462]{.measured src="spec:14.3.7"} | [0.7049]{.measured src="spec:14.3.7"} | [0.0046]{.measured src="spec:14.3.7"} | [0.0021]{.measured src="spec:14.3.7"} | none |
| 3 | [0.6202]{.measured src="spec:14.3.7"} | [0.5491]{.measured src="spec:14.3.7"} | [0.6041]{.measured src="spec:14.3.7"} | [-0.0073]{.measured src="spec:14.3.7"} | [-0.0095]{.measured src="spec:14.3.7"} | three of the level criteria were not measured |
| 4 | [0.6380]{.measured src="spec:14.3.7"} | [0.5670]{.measured src="spec:14.3.7"} | [0.6214]{.measured src="spec:14.3.7"} | [-0.0435]{.measured src="spec:14.3.7"} | [-0.0489]{.measured src="spec:14.3.7"} | severity GLM: drop of at least 4 noise sd in only [3 of 20]{.measured src="spec:14.2"} worlds, smallest [1.41]{.measured src="spec:14.2"}; one check not measured |

Two points stand out. First, the constants that made the worlds pass the realism checks at four
of the five levels also brought FR1 back near the values of the adopted family, and at level 0
above it. The constants of the first pass lowered FR1 more and failed the realism checks at every
level. Second, the rule on FR2 held at levels 0, 1 and 4 and failed at levels 2 and 3 in both
passes, although the design had expected it to fail for every wide family (D-173). Levels 0 and 1
have no interactions, so there the dictionary model learns nothing from other worlds and the rule
says nothing about the family. The noise runs
of level 3 were stopped when level 0 had failed, so level 3 has no verdict. The attempt says that
this wider family, with these constants, did not meet the criteria. It does not say that no wider
family can.

## Family risk

<!-- table: family_risk | producer: CLOSE | source: docs/spec.md §14.3.7 -->
Pending: FR1 per level on the family worlds 10000-10999, FR2 per cell on the open tasks, and the
resulting marks, generated by package CLOSE after the registration entry of the confirmation run.
<!-- end table: family_risk -->

## Hidden cells

<!-- table: hidden | producer: LB | source: the scoring workflow after the leaderboard opens -->
Pending: no hidden-cell result exists before the leaderboard opens. The reference rows on the
hidden cells are scored by the workflow like any entry (D-182), after the owner's release steps;
package LB provides the site that renders them.
<!-- end table: hidden -->

## Reproducibility across platforms

<!-- table: reproducibility | producer: REL | source: gate G2 on runners -->
Pending: the operating systems and numpy versions on which every golden snapshot matched, from
gate G2 on runners. Until then the checks run locally only (D-185); package REL records the runs.
<!-- end table: reproducibility -->

# Reproducibility and versioning

From 1.0.0 insbench follows Semantic Versioning [@semver] with a data clause: within a major
version the same call with integer seeds returns the same data in a verified environment, integer,
categorical and date columns bit for bit and floating-point columns within a relative tolerance of
[1e-10]{.fixed src="spec:14.11.2"} (specification §14.11.2). numpy may change the stream of a
distribution in a feature release [@kern2018nep19], so the package lists the numpy feature releases
on which the golden snapshots were verified and warns once outside them. A generator bug whose fix
would change data is not fixed within a major version; it is listed as an erratum. Four version
axes are kept apart: the package, the card schema, the suite identifier and the leaderboard rules.
The data of `suite-2027.1` are fixed by its published files and manifest, so a later package of the
same major version still regenerates the open half, and the hidden half is checked by the digests
of the manifest.

# Limitations

1. **The family.** Every world of a level shares one skeleton. Hidden seeds hide a world, not the
   family: a method tuned on the open worlds is tuned to the family. Anyone can read the family in
   the code. On the tuning worlds a prediction that uses no data of the task, apart from the true
   total, is above the limit of
   the rule on FR1 at levels 0, 1 and 4 (Section 6). A wider family was tried and not adopted, so
   what remains is the mark and the declared tracks.
2. **The critique of simulated benchmarks.** The components of the truth are a linear part,
   additive shapes and pairwise products, so a GLM, a GAM and a boosted model each meet a level
   built for their class [@curth2021doing]. The ceilings make this explicit; a ranking on insbench
   is a ranking on this family, not on real portfolios.
3. **Constants.** The only portfolio-derived targets are nine aggregates of freMTPL2
   [@dutang2018casdatasets], computed locally (D-132). In the calibration record at the start of
   stage v1.0, [2]{.measured src="spec:14.12.6"} rows are sourced, [74]{.measured src="spec:14.12.6"} are
   design choices with the status "frozen, no source", and
   [3]{.measured src="spec:14.12.6"} are not calibrated (specification §14.12.6). The driver-age
   shape of level 1 is exaggerated on purpose, and level 4 is a stress test.
4. **Scope.** One line of business; one period per policy, with no renewals and no cancellations;
   exposure independent of the features; clean claims. No review of the generator by practising
   actuaries has taken place.
5. **Scores.** Scores are not comparable across levels, sample sizes, targets or suites, and they
   are unbounded below; the floor of the leaderboard biases a cell mean upward for weak models
   (specification §14.8.3).
6. **Hidden truth.** The secrecy of a hidden sample rests on keyed streams and on HMAC-SHA-256, with
   the three residual channels of Section 7, and the protection of the truth against adaptive
   submissions is a protocol whose effect is estimated, not proven.
7. **Reproducibility** is promised for the verified environments only. At the time of writing the
   golden snapshots of v0.3 and v0.4 have been checked on one platform; the cross-platform gate
   has not run (D-185).
8. **Baselines.** The baselines use fixed settings of the library; they are reference points, not
   tuned competitors. No neural network and no tabular foundation model is among them.

# Availability

The source code is under the MIT licence and generated data are dedicated to the public domain
under `CC0-1.0` (the files `LICENSE` and `DATA_LICENSE` of the repository). At the time of writing
the repository is private; by the owner's decision it becomes public at the release candidate
`1.0.0rc1` (D-185). No release, no
tag and no upload to a package index exists, the hidden half of the suite has not been built, and
the leaderboard is switched off. Where the code, the suite and this text are archived, and under
which identifiers, is decided by the owner at publication. An open task of the suite is reproduced
by one call with the seeds that the suite definition records for it, for
example
`make_task(2, n_policies=200_000, dgp_seed=27102003, seed=27102503)` followed by
`.split("random", 0.2)` (specification §14.4).

# References {-}

::: {#refs}
:::
