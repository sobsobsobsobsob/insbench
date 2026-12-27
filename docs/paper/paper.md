---
title: "Working title, set by the owner: a pricing benchmark with known truth, oracle-relative Scores and hidden worlds"
author:
  - "Authors: to be filled by the owner"
date: "Draft as of insbench 1.0.0, not published"
abstract: |
  In public insurance portfolios the true expected claim frequency of a policy is unknown, so the
  distance of a pricing model from the best possible prediction cannot be measured. We describe
  insbench, a generator of synthetic motor portfolios with a known truth, and a benchmark built on
  it. A Score of 1 is the truth itself, 0 is the best constant prediction, and the claims of the
  test data add no noise. Five levels of difficulty are defined by what a linear and an additive
  model can reach. Their criteria were checked on worlds registered in advance; one criterion failed
  and holds on a larger sample chosen after the failure. The benchmark has 48 tasks with a published
  truth and 72 with a secret one. Participants can read the code of the generator, so we measure
  what that is worth. At level 1 a prediction from the code and the true total of a world, without
  any single claim, has a mean Score of [0.95]{.measured src="decisions:D-228"}; the best fitted
  baseline has [0.98]{.measured src="decisions:D-228"}. At levels 2 and 3 a model that combines the
  claims with shapes taken from the code is ahead of every fitted baseline on average, at level 3 by
  very little. By rules fixed in advance every part of the benchmark carries a mark: knowledge of
  the code reaches, or nearly reaches, the best fitted baseline, so a high Score need not come from
  the data. We report seven reference models and no entry of an outside participant. Most constants
  of the generator have no source, no real portfolio was used for validation, and a Score says
  nothing about a real portfolio.
bibliography: references.bib
link-citations: true
header-includes: |
  ```{=html}
  <style>
  body { counter-reset: figure table; }
  figcaption::before { counter-increment: figure; content: "Figure " counter(figure) ". "; }
  caption::before { counter-increment: table; content: "Table " counter(table) ". "; }
  th, td { font-size: 9pt; }
  </style>
  ```
  ```{=latex}
  \usepackage[margin=1in]{geometry}
  \usepackage{etoolbox}
  \AtBeginEnvironment{longtable}{\footnotesize\setlength{\tabcolsep}{3pt}}
  ```
---

::: {.draft-notice}
**Draft, not published.** This is a working draft kept in the project repository,
<https://github.com/sobsobsobsobsob/insbench> (decision D-180).
Authorship, venue and publication are the owner's decisions. A decimal number in the text is either
a constant of the specification or a measurement recorded in the specification (`docs/spec.md`), in
the decision log (`docs/decisions.md`) or in a generated table of this text. In the Markdown source
of this text every such number carries the name of its source. References of the form "specification
§n" and "D-nnn" point to those two files of the repository.
:::

# Introduction {#introduction}

Few policy-level insurance portfolios are public, and comparisons of pricing models rest on a small
number of data sets: a case study uses the claims of one French motor third-party liability
portfolio [@noll2018case], and a benchmark study of a generalised linear model, a boosted tree model
and neural networks uses four insurance data sets [@holvoet2025neural]. On such data the true
expected claim frequency of a policy is unknown. An observed test deviance mixes the error of the
model with the Poisson noise of the claims, so it cannot say how far a model is from the best
possible prediction, nor whether a gap between two models comes from their classes or from the
sample.

A generator that knows the truth can measure that distance. Competitions on generated data exist in
causal inference [@dorie2019automated; @hahn2019acic; @thal2023causal], and such benchmarks have a
known weakness: the characteristics of the data favour some algorithms over others
[@curth2021doing]. A pricing benchmark of this kind therefore has to say which structure each of
its worlds contains, measure how much knowledge of the generator itself is worth, and keep some
worlds out of reach of the people who tune their methods on the others.

This draft describes insbench, built in five stages (v0.1 to v0.4 and the freeze of v1.0), and
the benchmark built on it. Its contributions are:

1. a generator of motor portfolios (features along a fixed directed acyclic graph, claim counts,
   claim amounts, calendar time, high-cardinality features and data defects) whose truth is exact
   under every setting of its knobs ([Section 3](#generator));
2. an oracle-relative Score without claim noise and class ceilings that define a level by what a
   model class cannot reach ([Section 4](#score));
3. five levels whose present criteria were fixed before the acceptance run that is reported, with
   the record of an earlier run and of the one criterion that failed ([Section 5](#levels));
4. two statistics of family risk, which measure what knowledge of the generator is worth, with
   their results under rules fixed in advance, and the record of a wider structural family that was
   tried and not adopted ([Section 6](#family-risk), [Section 9.2](#marks) and
   [Section 9.3](#wider-family));
5. a frozen task suite whose hidden worlds derive from a secret key, and the rules of a
   leaderboard in which the precision of the published numbers, the fields returned and the
   number of submissions are treated as security parameters ([Section 7](#suite) and
   [Section 8](#leaderboard));
6. results of seven reference entries on the 48 open and the 72 hidden tasks of the suite, with the
   resolution of a comparison on the hidden tasks ([Section 9.1](#open-tasks) and
   [Section 9.4](#hidden-cells)).

The leaderboard is open ([Section 13](#availability)). The seven reference entries were scored on
the hidden tasks before the opening, and their results are the only results on hidden tasks in this
text. No entry of an outside participant is quoted.

Four appendices hold what a reader looks up: the symbols and short names of this text
([Appendix A](#notation)), the knobs of a world ([Appendix B](#knobs)), the card that describes a
task ([Appendix C](#card)) and the acceptance runs with what went wrong ([Appendix D](#protocols)).

# Related work {#related-work}

**Benchmarks with simulated truth.** In the competition that @dorie2019automated describe, the
researchers who created the data were distinct from those who submitted methods. @hahn2019acic
document the data generating processes of the 2017 challenge of the Atlantic Causal Inference
Conference, @thal2023causal give the lessons of its 2022 competition, and
@shimoni2018benchmarking propose a benchmarking framework with simulated outcomes on real
covariates and automatic evaluation. insbench takes this design to pricing. Its generator is
part of the package, where every participant can read it, and it adds class ceilings, so that a
result can be read against what a model class could reach at all.

**The critique of simulated benchmarks.** @curth2021doing state that the characteristics of
benchmark datasets favour some algorithms over others, and that the assumptions behind such
comparisons are neglected. Models that are themselves learned across millions of synthetic datasets
[@hollmann2025tabpfn] sharpen the point: a public generator can become a training prior. Our answer
has three parts, and none of them removes the problem: the ceilings state the structure of every
level ([Section 4](#score)), the family-risk statistics and two reference rows measure what
knowledge of the family is worth ([Section 6](#family-risk) and [Section 9.2](#marks)), and a
ranking on insbench is described as a ranking on its family ([Section 10](#discussion)).

**Forecasting competitions.** The M4 and M5 competitions compared forecasting methods on common
data [@makridakis2020m4; @makridakis2022m5], and @makridakis2018objectivity discuss objectivity,
reproducibility and replicability in forecasting research. The suite of [Section 7](#suite) is
organised as a competition with a withheld truth: open and hidden tasks, a fixed definition and a
planned retirement that reveals the hidden seeds.

**Adaptive overfitting.** Leaderboards that return scores on a fixed holdout invite adaptation to
it. @blum2015ladder name limits on the precision of the returned scores and on the rate of
re-submission as the heuristics in use, and propose a mechanism of their own, the Ladder;
@dwork2015reusable and @dwork2015generalization give a method for reusing a holdout set adaptively.
A meta-analysis of over one hundred Kaggle competitions found little evidence of substantial
overfitting [@roelofs2019metaanalysis]. The setting of [Section 8](#leaderboard) differs in one way
that matters: the Score of insbench has no noise from the claims, so every returned digit is
information about the hidden truth, and an argument from the sampling noise of the holdout does not
bound what a participant learns.

**Tabular benchmarks on real data.** Benchmark suites of real tabular datasets compare model
families without a known truth [@grinsztajn2022tree; @mcelfresh2023neural]; TabArena is a
continuously maintained "living" benchmark with a public leaderboard [@erickson2025tabarena], the
opposite design choice to a frozen suite.

**Actuarial modelling and evaluation.** A case study on French motor third-party liability claims
[@noll2018case], work that nests classical actuarial models into neural networks
[@schelldorfer2019nesting] and the textbook of @wuthrich2023statistical are the actuarial background
of the baselines of insbench. @henckaerts2021boosting study tree-based machine learning methods for
tariff plans, and @holvoet2025neural compare a GLM, a boosted tree model and neural networks on four
insurance data sets. Recent work evaluates newer architectures for pricing: a tabular foundation
model against a GLM and gradient boosting on two public motor liability datasets
[@deprez2026tabpfn], and a small recursive network for insurance pricing on tabular data
[@padayachy2026tabtrm]. On the choice of metric, @wuthrich2023gini discusses model selection with
Gini indices under auto-calibration and @denuit2021autocalibration autocalibration and
Tweedie-dominance; insbench reports the Gini index only as a ratio to the oracle's and next to
calibration ([Section 4](#score)).

**Simulators and synthetic insurance data.** There are simulators of individual claims
[@gabrielli2018simulation; @avanzi2021synthetic], the first of them built to test reserving methods.
Generative models that synthesise insurance or telematics data [@kuo2019generative;
@cote2020synthesizing; @so2021telematics] pursue a different aim: imitation without an oracle. Two
Python packages offer synthetic insurance data: one has motor and home data with known data
generating processes [@insurancedatasets2026], the other fits a vine copula to a user's portfolio
and samples from it [@insurancesynthetic2026]. We are not aware of a pricing benchmark that combines
a family of generated worlds with difficulty levels, an oracle-relative metric, hidden worlds and a
leaderboard; our search was not systematic.

# The generator with known truth {#generator}

The generator is specified in full in the specification (§1 to §14); this section gives its
structure.

**Worlds, portfolios and tasks.** A *world* is fixed by a level, its knobs and an integer
`dgp_seed`; it holds the functions that map features to the true frequency and severity. A
*portfolio* is a sample of policies drawn by an integer `seed`. A *task* is a world with a
portfolio, its claims and its splits. A *knob* is a parameter of the generator that a user can set;
[Appendix B](#knobs) lists all 29. All randomness comes from named streams: world streams are fed by
`dgp_seed` and sample streams by `seed`, each stream draws once per quantity, and every quantity
that may grow later has a stream of its own, so a task with fewer policies is a prefix of a task
with more (specification §2). [Figure 1](#fig-path) shows the path from a world to the Score of
[Section 4](#score).

<!-- figure: path | source: a schematic; docs/spec.md §2, §8 and §14.5 -->
![The path from a world to a Score. Grey boxes belong to the generator, white boxes to a
participant. The claims of the test part are never used for the Score. In an open task everything is
published. In a hidden task the seeds, the truth and the test claims stay
secret.](figures/path.svg){#fig-path
alt="Flow chart. A world and a portfolio give the truth and the records of a task. The records are
split into a training part with claims and a test part without them. A model is fitted on the
training part and predicts the test part. The Score compares the prediction with the truth."}

**Features and exposure.** Ten rating features follow a directed acyclic graph that is the same
in every world: driver age, licence years, bonus-malus, vehicle age, power and brand, fuel, region,
density and area, with five couplings to a parent whose strength is a knob. Features are sampled
sequentially along this graph of conditional distributions. No copula is fitted to data; one
conditional, the postcode given region and density, is defined through a Gaussian latent variable
shared with the density (specification §12.5, D-095). Higher levels add noise features, vehicle
models nested in brands and postcodes nested in regions with a spatially correlated effect.
Exposure is drawn independently of the features.

**True frequency.** The linear predictor is a weighted sum of standardised components: `lin` (linear
effects of transformed numeric features and one-hot effects), `nonlin` (shape-constrained smooth
main effects, monotone or U-shaped, and step functions), `inter` (pairwise products, residualised on
the additive functions of their own features), and from v0.3 the vehicle-model and postcode effects.
Let $\eta$ be that sum and $R$ a reference sample of 200 000 policies drawn from the world. With
$\operatorname{sd}_R$ the standard deviation on $R$ and
$\tilde\eta = \eta / \operatorname{sd}_R(\eta)$, the true yearly frequency $\lambda_i$ of policy $i$
is given by
$$
\log \lambda_i = \beta_0 + s\, \tilde\eta_i ,
$$
where $s$ is the standard deviation of $\log\lambda$ on $R$ and $\beta_0$ sets the exposure-weighted
mean of $\lambda$ on $R$ to the target frequency (specification §5). With $e_i$ the exposure of the
policy in years, claim counts are $N_i \sim \text{Poisson}(e_i \lambda_i \Theta_i)$ with a gamma
frailty $\Theta_i$ of mean one; the oracle is $\lambda_i$, not $\lambda_i \Theta_i$, because the
features carry no information on $\Theta_i$.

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

**What stays exact.** Under every knob setting the truth of a policy is a deterministic function of
the world and of the policy's clean features, start date and exposure, and every task carries it
(`lambda_true`, `mu_true`, `pp_true`): these are synthetic data for research, and the oracle is part
of the product. The *card* of a task records its world, its knobs and its two seeds
([Appendix C](#card)).

# The oracle-relative Score and class ceilings {#score}

**Expected excess deviance.** For predicted frequencies $\hat\lambda_i$ and exposures $e_i$,
$$
\Delta_i = 2 e_i\, h(\lambda_i, \hat\lambda_i),
\qquad
h(a, b) = a \log\frac{a}{b} - a + b,
\qquad
\text{Excess}(\hat\lambda) = \frac{\sum_i \Delta_i}{\sum_i e_i} .
$$
The sums run over the policies of the part that is scored. $\Delta_i$ is the expected difference
between the Poisson deviance of the prediction and that of the oracle given the features, for any
distribution of $N_i$ with mean $e_i\lambda_i$, the frailty mixture included (specification §8.1).
This holds because the Poisson deviance is a Bregman divergence; Bregman functions are exactly the
scoring functions that are consistent for the mean [@gneiting2011making]. Severity and pure premium
are scored by Tweedie deviances: the severity with power 2 and weights $e_i\lambda_i$, the pure
premium with a power between 1 and 2, by default [1.5]{.fixed src="spec:10.7"}, and weights $e_i$.
The expected excess observed deviance is again the deviance with the truth in place of the
observation (specification §10.7). Excess is therefore a property of the prediction and the truth
alone: the simulated claims of the test part add no noise to it. The Score of a fitted model still
varies with the claims on which the model was trained.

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
and the minimiser is the Kullback-Leibler projection of the truth on the class, which exists and is
unique (specification §8.7). Two classes are computed: *linear*, log-linear in the design of the
generalised linear baseline, and *additive*, with an indicator of every value of each integer
feature, a spline of log density and one-hot categorical effects. Both classes read the nine rating
features that enter the truth; the tenth, the area, is a coarser form of the density and enters
neither the truth nor the classes. At levels 0 to 2 the difference additive minus linear is
therefore the share of the attainable Score that needs non-linear main effects, and one minus
additive is the share that only interactions carry. At levels 3 and 4 one minus additive also holds
the effects of the vehicle models and the postcodes, which belong to neither class. At level 4 the
ceilings are computed from the clean features. A ceiling is an in-sample optimum and therefore
optimistic on small test parts. It bounds the members of its class and nothing else: a tree
ensemble, or a mixed model that reads the vehicle model and the postcode, can exceed it. Ceilings
exist for the frequency only.

**Diagnostics.** The evaluation report also gives the observed deviances, the Gini index of the
prediction with its ratio to that of the oracle, and calibration by deciles. Following the
discussion of Gini indices under auto-calibration [@wuthrich2023gini; @denuit2021autocalibration],
the Gini index is reported only as a ratio and next to calibration; the Score is the only number
that ranks.

# Levels 0-4 and their pre-registered criteria {#levels}

A level adds one kind of structure to the truth and is defined by criteria on class ceilings, not
by which model scores best (specification §7, D-057). [Table 1](#tbl-structure) names the levels.

::: {#tbl-structure}
Table: The five levels and the structure that each of them adds.

| Level | Name | Structure that the level adds |
| ------- | -------------- | ------------------------------------------------------------ |
| 0 | `glm` | log-linear truth: a Poisson GLM on the linear design is correctly specified |
| 1 | `smooth` | smooth monotone and U-shaped main effects that the linear design cannot follow; additive |
| 2 | `interactions` | pairwise interactions that no additive model represents, step functions, noise features |
| 3 | `geography` | hundreds of vehicle models and postcodes with spatially correlated risk |
| 4 | `real_life` | level 3 with a heavy severity tail, moderate drift and data defects |
:::

[Table 2](#tbl-levels) gives the settings behind these names; [Appendix B](#knobs) has the range of
every knob.

<!-- table: levels | producer: PAPER | source: insbench.list_levels() -->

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

<!-- end table: levels -->

**Criteria.** At level 0 the linear ceiling is one up to rounding, the GLM reaches a Score of at
least [0.95]{.fixed src="spec:9"}, and its coefficients are recovered: a robust joint Wald test
compares them with the true ones, and its $p$-value has to be at least [0.001]{.fixed src="spec:9"}.
At level 1 the additive ceiling is at least [0.98]{.fixed src="spec:9"} and additive minus linear at
least [0.08]{.fixed src="spec:9"}; at level 2 one minus additive is at least
[0.08]{.fixed src="spec:9"} (specification §9). Levels 3 and 4 have criteria of their own on the
shares of the high-cardinality effects, on drift and on the cost of defects (specification §12.12
and §13.12). The baselines are fitted and reported at every level; the ranking among them is a
result, not a criterion.

**The levels seen through their ceilings.** [Figure 2](#fig-ceilings) shows what the two model
classes can reach in the cells of the suite of [Section 7](#suite). A cell is a level with a kind of
split; `L4T` is level 4 with a test part that is later in time. In `L0` a linear model can reach the
truth. In `L1` it can reach [0.8480]{.measured src="table:base_open"}, and smooth main effects close
the gap. In `L2` the additive class stops at [0.7894]{.measured src="table:base_open"}, and only
interactions can add the rest. In the last three cells the rest also holds the effects of the vehicle
models and the postcodes.

<!-- figure: ceilings | source: docs/paper/tables/base_open.md -->
![Class ceilings of the frequency Score by cell: the largest Score that a member of the class can
reach on the test part. They are computed from the truth and not from fitted models. Every bar is a
mean over the 8 open worlds of the cell. The ceilings differ between the worlds of a cell, with a
standard deviation of at most [0.0476]{.measured src="table:base_open"}, which the bars do not
show.](figures/ceilings.svg){#fig-ceilings
alt="Stacked bars from 0 to 1, one per cell. The linear class fills the whole bar in L0 and less in
every other cell. The additive class fills the rest in L1. From L2 on a part of the bar lies outside
both classes, about a fifth in L2 and about a third in L3, L4 and L4T."}

**Tuning and acceptance worlds.** Presets are tuned on the worlds `dgp_seed` 0-99. The criteria of
each stage are checked on acceptance worlds that are never used for tuning and whose ranges were
recorded in the decision log before any of them was generated: 1000-1019 for v0.1 and v0.2 (D-023),
2000-2019 for v0.3 and 3000-3019 for v0.4 (D-090, D-129). The registration is an entry of the
project's own decision log, not of an outside registry. The rule is that no threshold is changed
after its run. Twice a criterion was changed in another way: those of v0.1 were replaced after a
first run, and one of v0.2 got a larger sample after it had failed. Both records follow.

**The first run of v0.1.** The worlds 1000-1019 were not fresh for the criteria of
[Table 3](#tbl-acceptance). They had been run once under the first criterion of v0.1, by which a
given baseline had to lead at each level. It held at levels 0 to 2, in all 20 worlds. After a design
review the generator and the criteria were changed on the same day, and the same worlds were run
again with other samples (D-057, D-058, D-250;
[pull request 2](https://github.com/sobsobsobsobsob/insbench/pull/2) of the repository). The table
reports this second run. The criteria of v0.2 were written after both runs and used the same worlds.

**The drift criterion.** The strength of the drift in the drift criterion of v0.3 was itself tuned,
on tuning worlds, until every model scored lower out of time by a margin ([Appendix D](#protocols)).
The criterion therefore shows that a strong drift lowers the out-of-time Score of every model. It
says nothing about the strength of drift in practice.

**A criterion that failed.** At level 0 the severity coefficients of a gamma GLM must be recovered
with a robust joint Wald $p \ge$ [0.001]{.fixed src="spec:10.10"}. In the acceptance of v0.2 this
failed in world 1015 at 200 000 policies, with $p =$ [1.06e-4]{.measured src="decisions:D-179"}, and
the failure stayed on record through two further stages. The owner decided it on 2026-12-17 (D-179):
the criterion runs on 1 000 000 policies, a size argued from the tuning worlds alone, and in
addition on twenty fresh level-0 worlds, 5000-5019, registered with the test before any of them
existed and before world 1015 was run at the new size. In the one run that followed, the criterion
held in [20 of 20]{.measured src="decisions:D-179"} acceptance worlds, with the smallest $p$
[0.0453]{.measured src="decisions:D-179"} and $p =$ [0.331]{.measured src="decisions:D-179"} in
world 1015, and in [20 of 20]{.measured src="decisions:D-179"} fresh worlds, with the smallest $p$
[0.0645]{.measured src="decisions:D-179"}. Because the decision was taken after the failure, the
fresh worlds, not world 1015, are the independent check.

[Table 3](#tbl-acceptance) lists every acceptance criterion of v0.1 to v0.4 with the result that the
specification records; [Table 17](#tbl-names) explains the names of the models.
[Appendix D](#protocols) tells how the runs were made, where the thresholds come from and what else
did not go as planned. Most criteria are properties of the generator that
its construction makes likely. They show that the generator does what its specification says; they
do not show that its worlds resemble a market.

<!-- table: acceptance | producer: PAPER | source: docs/spec.md §9, §10.10, §12.12, §13.12 -->

::: {#tbl-acceptance}
Table: The acceptance criteria of v0.1 to v0.4 and their recorded results. A criterion must hold in every world of the row unless it names a smaller number. Worlds are given by their `dgp_seed`.

| Stage | Criterion | Worlds | Recorded result | Verdict | Source |
| ------ | -------------------------------------------- | ------------ | ---------------------------------- | --------- | -------------- |
| v0.1 | Level 0: linear ceiling 1 up to rounding; Score of `PoissonGLM` at least 0.95; Wald $p$ of its coefficients at least 0.001 | 1000-1019 | smallest Score 0.9848, smallest $p$ 0.196; 20 / 20 worlds | holds | §9 |
| v0.1 | Level 1: additive ceiling at least 0.98; additive minus linear at least 0.08 | 1000-1019 | smallest additive ceiling 0.999983, smallest difference 0.1024; 20 / 20 worlds | holds | §9 |
| v0.1 | Level 2: one minus additive at least 0.08 | 1000-1019 | smallest value 0.1905; 20 / 20 worlds | holds | §9 |
| v0.1 | Levels 0-2: claim frequency of 1 000 000 policies within ±2 % of the target | 1000 | +0.23 %, −0.22 % and +0.32 % | holds | §9 |
| v0.2 | Levels 0-2: mean severity of 1 000 000 policies within ±5 % of the target, in three settings | 1000 | recorded as met, without values | holds | §10.10 |
| v0.2 | The severity knobs leave the features, the true frequency and the split unchanged | snapshots | recorded as met | holds | §10.10 |
| v0.2 | Level 0: Wald $p$ of the severity coefficients at least 0.001, on 200 000 policies | 1000-1019 | 19 of 20 worlds; $p$ = 1.06e-4 in world 1015 | **fails** | §10.10 |
| v0.2, amended | The same criterion on 1 000 000 policies, a size decided after that failure | 1000-1019 | 20 of 20 worlds; smallest $p$ 0.0453, world 1015 $p$ = 0.331 | holds | §10.10, D-179 |
| v0.2, amended | The same criterion on 1 000 000 policies in fresh worlds | 5000-5019 | 20 of 20 worlds; smallest $p$ 0.0645 | holds | §10.10, D-179 |
| v0.3 | L3.1: `PoissonGLMM` has a higher Score than the flat `PoissonGLM` in at least 18 of the 20 worlds | 2000-2019 | 20 of 20 worlds; smallest difference 0.4254, median 0.5535 | holds | §12.12, §13.12 |
| v0.3 | L3.2: the same against `PoissonGLM` without the columns `vehicle_model` and `postcode` | 2000-2019 | 20 of 20 worlds; smallest difference 0.0613, median 0.0763 | holds | §12.12, §13.12 |
| v0.3 | L3.3: the vehicle-model and postcode effects carry at least 0.08 of the variance of the true log frequency | 2000-2019 | 20 of 20 worlds; smallest share 0.1679 | holds | §12.12, §13.12 |
| v0.3 | Level 3: claim frequency of 1 000 000 policies within ±2 % of the target; new knobs leave unrelated outputs unchanged | 2000 | recorded as met | holds | §12.12, §13.12 |
| v0.3 | With drift switched on, every model scores lower out of time than on the random split, at levels 0-3 and in every world | 2000-2019 | 12 of 12 tests pass; smallest loss of a fitted model 0.1280 | holds | §12.12, §13.12 |
| v0.4 | A1: without defects the data are those of v0.3, bit for bit | fast tests | recorded as met | holds | §13.12 |
| v0.4 | A2: defects change the observed records only, in seven settings | 3000 | met in every setting | holds | §13.12 |
| v0.4 | A3: every evaluation uses the clean truth, and the oracle scores exactly 1 | 3000-3019 | no failure, both splits, three targets | holds | §13.12 |
| v0.4 | L4.1: every baseline fits the defective data and predicts finite positive values | 3000-3019 | every fit in every world | holds | §13.12 |
| v0.4 | L4.2: each of six models scores lower with the defects than without, in at least 18 of the 20 worlds | 3000-3019 | 20 of 20 worlds for each model; smallest drop 0.033 (`PoissonGAM` without the two columns) | holds | §13.12 |
| v0.4 | L4.3: vehicle-model and postcode share at least 0.08; one minus additive at least 0.08; the frozen-time oracle loses out of time; the severity tail is on | 3000-3019 | smallest share 0.160; smallest value 0.268; smallest loss 0.0098; tail on in 20 of 20 worlds | holds | §13.12 |
| v0.4 | Level 4: claim frequency of 1 000 000 policies within ±2 % of its expectation | 3000 | −1.04 % | holds | §13.12 |
:::

The criteria of v0.1 to v0.3 were run again with the code of v0.4 (§13.12): 4493 passed and 1 failed, the failure being the severity criterion in world 1015; the drift criterion was run separately.

<!-- end table: acceptance -->

# Measuring family risk and trying a wider family {#family-risk}

Every world of a level shares one skeleton: the same features, the same component types, the same
directions of the main effects. A reader of the generator code can build any number of worlds of a
level and learn from them. Stage v1.0 measures what that is worth. It also tried a wider family of
worlds, in which such knowledge should be worth less, and did not adopt it.

**Two statistics.** Both measure what knowledge of the family is worth on a task (specification
§14.3, D-173).

- FR1 is the mean Score, floored at zero, of a zero-data family prior: for each world, the
  exponential of the mean of $\log\lambda$ over the other worlds of the family, rescaled to the
  world's own true total. It uses no training data.
- FR2 is the mean floored Score of a pair-conditional dictionary model minus $S_\text{ref}$, the
  best mean floored Score of a fitted baseline on the same tasks. The dictionary model is fitted
  on the training claims of the task, but the shapes of its pair terms are learned from 80 other
  worlds of the generator. Levels 0 and 1 have no interactions. There the dictionary is empty, the
  model is an additive one with a ridge penalty, and FR2 says nothing about the family.

**The rules and the mark.** The rule R-FR1 holds at a level when FR1 is at most $S_\text{ref}$ minus
[0.08]{.fixed src="spec:14.3.4"}. The rule R-FR2 holds in a cell when FR2 is at most
[-0.02]{.fixed src="spec:14.3.4"}. $S_\text{ref}$ depends on the tasks on which it is taken: the
tuning worlds 0-19 of the level for R-FR1, and the 8 open tasks of the cell for R-FR2. So the two
rules compare with slightly different numbers. A cell of the suite carries the mark
`family-informative` when one of the two rules fails for it. The mark is shown on the leaderboard
and changes no Score, rank or quota. Both margins were fixed before any measurement and have no
source (D-173). No constant of the generator was tuned to FR1 or FR2.

**How the rules were judged.** R-FR1 was judged once, on 1000 worlds per level that had not been
built before (`dgp_seed` 10000-10999). The entry that fixes the code, the reference Scores, the
limits and the consequence of a failure was committed before the run (D-227). R-FR2 was judged on
the open tasks, with the reference entries of [Section 9.1](#open-tasks).

**A wider family that was not adopted.** Behind an optional knob a world also drew its structure:
which features act, which of six monotone shape families each smooth effect follows, the shape of
the driver-age valley, and which of 35 feature pairs interact. The default stayed the family of v0.1
to v0.4, unchanged bit for bit. The protocol was fixed before the first run (D-174). The constants
could be tuned in at most two passes on the tuning worlds. Realism checks bounded the relativities
and the largest frequency by those of the existing family and required a minimum effect of driver
age and bonus-malus. Every level had to meet its own criteria as well. The no-go rule, approved by
the owner, said that the knob is dropped if levels 0 and 2 do not both pass. In the first pass the
relativities were too large at every level. The second pass used narrower constants. Level 2 then
met every check, but at level 0 the loss of Score under drift was only
[3.82]{.measured src="spec:14.2"} standard deviations of the sampling noise in one of twenty worlds,
where four were required. The rule applied and the knob was dropped (D-217, specification §14.2).
The miss was small and a repetition could have passed. It was not repeated, because a second try
after a failure would have been a third pass. [Section 9.3](#wider-family) gives the numbers and
says what was lost with it.

# The suite with hidden worlds {#suite}

**Composition.** The suite `suite-2027.1` has six cells: one per level with a random split, and a
second cell of level 4 with an out-of-time split. Each cell has 20 worlds, 8 open and 12 hidden, so
the suite has 48 open and 72 hidden tasks. Each task has 200 000 policies, a test part of 40 000
policies and three targets (frequency, severity, pure premium). One task is one world, one sample
and one split; no seed occurs in two tasks (specification §14.4, D-158). An open task publishes its
seeds, its truth and its test labels, and it is reproduced by one public call to `make_task`. The
48 open worlds were all built at the first attempt, and the package holds the digests of their data
(D-231). The hidden tasks are built with the key of the next paragraph, and the package holds their
digests too. Two practice suites with one open and one hidden task per cell use a public practice
key.

**Hidden seeds.** Every hidden seed derives from one 256-bit master key $K$ per suite through
HMAC-SHA-256 [@krawczyk1997hmac], bound to a recorded descriptor of the task (level, size, split,
the names and hash of the knobs, the version of the generator). Let $F(\kappa, x_1, \dots, x_k)$ be
the HMAC with the key $\kappa$ of the fields $x_1$ to $x_k$, joined by a separator. The task key is
$T = F(K, \texttt{insbench.suite.v1}, \texttt{task}, \text{suite}, \text{task}, d)$ with $d$ the
hash of the descriptor, and `dgp_seed` and `seed` are the first 128 bits of further derivations from
$T$ (specification §14.5, D-159). An operator error that changes the descriptor gives unrelated
seeds, never a related task, and a check of the descriptor catches it.

**Sample secrecy.** For a hidden task the sample streams take their entropy from an HMAC of the
seed and the stream key instead of the seed itself, the policy identifiers are relabelled by a
secret permutation, and the claim identifiers are renumbered within each published file
(specification §14.5, D-160). The test part of a hidden task publishes the relabelled identifier,
the features, the recorded exposure and the start date of each policy, and nothing else.

**What a participant can learn from the files.** The specification lists, for an attacker with the
source code, every published file and unlimited computation short of breaking HMAC-SHA-256, what
each published item gives (specification §14.5.8). Three residual channels remain and are stated:
the order of ties on the boundary day of the out-of-time split, the raw exposure streams at level 4,
and ratios of claim amounts. Under that assumption on HMAC-SHA-256, the key, the task keys, the
seeds, the test claims and the truth of a test policy are not derived from the published files; the
protection of the truth against adaptive submissions is the subject of [Section 8](#leaderboard).
None of this hides the family (specification §14.5.8): the truth of a hidden task can be predicted
to some extent without its data, and FR1 measures how well.

**Truth custody.** No truth file of a hidden task is stored. The scoring job regenerates each
hidden task from the key in a hash-pinned environment and scores only if world-dependent column
digests of the regenerated files equal the committed manifest; otherwise nothing is scored
(D-162, D-163). A digest compares floating-point columns at a relative tolerance of
[1e-10]{.fixed src="decisions:D-161"}, so the check does not depend on the bytes of a compressed
file.

**Retirement.** A key belongs to one suite. At a planned retirement the task keys, never the master
key, are revealed; anyone can check them against the per-task commitments of the manifest and
rebuild the hidden tasks without the key (D-165).

# The leaderboard and its rules {#leaderboard}

**Submissions.** A submission is a pull request that adds one metadata file and one float32 array
per task and target, aligned by position with the published test file; the pull request is never
merged, no participant code runs, and a validation workflow without secrets checks the files before
any scoring (specification §14.7, D-166). The submitter releases the prediction files under
`CC0-1.0`. The rules `2027.1-r1` are the owner's (D-167).

**The number per task and per cell.** Per task and target only the Score of [Section 4](#score) is
computed, with Tweedie power [1.5]{.fixed src="spec:14.8.1"} for the pure premium; no other field of
the evaluation report is computed or returned for a hidden task. Per cell the leaderboard publishes
the mean and the standard deviation over worlds of the Scores floored at zero, with the count of
floored worlds: for hidden cells to [0.01]{.fixed src="spec:14.8.2"}, for open cells to
[0.0001]{.fixed src="spec:14.8.2"} and with the unfloored Score of every world (specification
§14.8.2). A cell is entered whole. Rows are sorted by the mean of the six hidden frequency cell
means; the three targets are never combined into one number.

**Probing.** Because the Score has no claim noise and is unbounded below, full-precision per-world
Scores would reveal the hidden truth: the number of test policies plus two submissions would give
the products $e_i\lambda_i$ of one world exactly (specification §14.8.7). The defences are the Score
as the only returned number, the floor at zero, whole cells, the published precision, and quotas on
scored submissions per account and per day; together they limit what a participant learns from the
table, and the rules page states the residual. We measured it with fitted baselines on the
[48]{.fixed src="spec:14.8.7"} open tasks. If every scored slot of a year were spent on it, choosing
among variants of one frequency model would gain up to [0.007]{.measured src="spec:14.8.7"} on a
hidden cell mean, and choosing among models of different kinds about
[0.02]{.measured src="spec:14.8.7"}. Deliberate probing would gain
[0.025 to 0.035]{.measured src="spec:14.8.7"}, and up to [0.054]{.measured src="spec:14.8.7"} in one
cell, for a strong model as for a weak one. One account in a year gains about
[0.001]{.measured src="spec:14.8.7"} by probing. These are gains of the attacks that we tried, not
proven bounds.

**Tracks.** An entry declares its track (specification §14.8.4, D-170). The *blind* track declares
that neither the generator code, nor data of other worlds, nor the truth of open tasks informed
the predictions; the *open* track has no condition; the *reference* track holds the seven
reference rows of the maintainers, among them the family prior and the family dictionary of
[Section 6](#family-risk). No code of a participant is run, so declarations cannot be verified, and
the site says "declared track".

**Operation.** Scoring is unattended and runs in a workflow in which one step of one job sees the
key; results are recorded in a ledger authenticated with a key derived from the master key, and a
static site shows the tables (specification §14.9, D-168, D-169). The process was rehearsed with the
practice key, first on a local stand-in for the hosting service (D-222) and then in a practice round
on the service itself, in which nobody from outside took part (D-239, D-247). The seven reference
rows of `suite-2027.1` were scored next, and after them the leaderboard was opened to participants
(D-247). No pull request from a fork had been tried by then, so the first entry from outside is also
the first test of that path.

# Results {#results}

The results on the open tasks and those of the rule R-FR1 come from one machine (macOS on arm64,
Python 3.12.15, numpy 2.5.3; D-228, D-234). The hidden cells were scored by the workflow of
[Section 8](#leaderboard). [Table 9](#tbl-wider-prior) and [Table 10](#tbl-wider-dictionary) quote
the specification and the decision log. All other tables of this section are generated from the
documents of the repository by `docs/paper/make_tables.py`, and the figures are drawn from these
tables by `docs/paper/make_figures.py`.

## Baselines on the open tasks {#open-tasks}

Seven reference entries were fitted once, on 2026-12-22, on the training part of each of the 48 open
tasks (D-234). A second run with insbench 1.0.0 on the published files gave the same Scores (D-247).
Five of them see only the data of the task: a constant, a Poisson GLM, a Poisson additive model, a
boosted tree model and a Poisson mixed model. The two `family` entries use the code of the
generator. [Table 17](#tbl-names) has the class of the library behind each entry. `family-prior` is
the prior of FR1 with its total set from the training claims, and `family-dictionary` is the model
of FR2. All models have the default settings of the library, also for the columns that they read
(D-225). In `L0` to `L2` the mixed model has no vehicle model and no postcode to shrink and is the
same model as the GLM. [Table 4](#tbl-open-frequency) has the frequency Scores,
[Table 5](#tbl-open-amounts) the two other targets.

<!-- table: base_open | producer: BASE | source: docs/results/suite-2027.1-open.md -->

::: {#tbl-open-frequency}
Table: Frequency Scores on the open tasks of `suite-2027.1`: mean ± standard deviation over the 8 open worlds of a cell, one fit per world. A Score below 0 counts as 0; (n*) is the number of worlds in which that happened. The last two rows are class ceilings, not models.

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| `baseline-null` | 0.0000 ± 0.0000 (8*) | 0.0000 ± 0.0000 (8*) | 0.0000 ± 0.0000 (8*) | 0.0000 ± 0.0000 (8*) | 0.0000 ± 0.0000 (8*) | 0.0000 ± 0.0000 (8*) |
| `baseline-glm` | 0.9904 ± 0.0019 | 0.8397 ± 0.0244 | 0.7014 ± 0.0481 | 0.1514 ± 0.0691 | 0.0519 ± 0.0709 (3*) | 0.0018 ± 0.0034 (6*) |
| `baseline-gam` | 0.9758 ± 0.0043 | 0.9817 ± 0.0022 | 0.7343 ± 0.0372 | 0.1626 ± 0.0722 | 0.0832 ± 0.0843 | 0.0231 ± 0.0286 (3*) |
| `baseline-lightgbm` | 0.9338 ± 0.0089 | 0.9511 ± 0.0036 | 0.8998 ± 0.0237 | 0.7692 ± 0.0223 | 0.6734 ± 0.0368 | 0.6439 ± 0.0235 |
| `baseline-glmm` | 0.9904 ± 0.0019 | 0.8397 ± 0.0244 | 0.7014 ± 0.0481 | 0.6683 ± 0.0152 | 0.5693 ± 0.0255 | 0.5388 ± 0.0252 |
| `family-prior` | 0.9306 ± 0.0245 | 0.9595 ± 0.0216 | 0.7272 ± 0.0590 | 0.6279 ± 0.0448 | 0.5291 ± 0.0489 | 0.4732 ± 0.0488 |
| `family-dictionary` | 0.9358 ± 0.0082 | 0.9463 ± 0.0063 | 0.9166 ± 0.0131 | 0.7727 ± 0.0359 | 0.6476 ± 0.0337 | 0.6099 ± 0.0331 |
| *linear ceiling* | 1.0000 ± 0.0000 | 0.8480 ± 0.0234 | 0.7163 ± 0.0476 | 0.6128 ± 0.0137 | 0.6247 ± 0.0234 | 0.5924 ± 0.0302 |
| *additive ceiling* | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.7894 ± 0.0324 | 0.6683 ± 0.0149 | 0.6781 ± 0.0235 | 0.6486 ± 0.0304 |
:::

`baseline-lightgbm` is above the additive ceiling in this many open worlds: 0 of 8 (`L0`), 0 of 8 (`L1`), 8 of 8 (`L2`), 8 of 8 (`L3`), 3 of 8 (`L4`), 3 of 8 (`L4T`).

::: {#tbl-open-amounts}
Table: Severity and pure premium on the same tasks, in the same form. The Score of `baseline-null` is 0 in every cell and is left out.

| Target | Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| -------------- | ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| severity | `baseline-glm` | 0.9586 ± 0.0127 | 0.8479 ± 0.0159 | 0.7091 ± 0.0140 | 0.5885 ± 0.0170 | 0.4472 ± 0.0427 | 0.4088 ± 0.0568 |
| pure premium | `baseline-glm` | 0.9894 ± 0.0032 | 0.8509 ± 0.0197 | 0.7724 ± 0.0381 | 0.3871 ± 0.0348 | 0.2978 ± 0.0310 | 0.2555 ± 0.0510 |
| pure premium | `baseline-lightgbm` | 0.8166 ± 0.0271 | 0.8943 ± 0.0128 | 0.7931 ± 0.0343 | 0.6656 ± 0.0255 | 0.5163 ± 0.0407 | 0.4900 ± 0.0432 |
:::

::: {#tbl-open-pairs}
Table: Paired differences of the frequency Score, first entry minus second: mean ± standard deviation over the 8 open worlds, and in brackets the half-width of the 95 % interval (Student t) that a mean difference over the 12 hidden worlds of the cell would have if its standard deviation were that of the open worlds.

| Pair | L0 | L1 | L2 | L3 | L4 | L4T |
| ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| `baseline-glm` − `baseline-gam` | +0.0146 ± 0.0040 (0.0025) | −0.1420 ± 0.0246 (0.0156) | −0.0328 ± 0.0152 (0.0097) | −0.0112 ± 0.0042 (0.0027) | −0.0421 ± 0.0127 (0.0081) | −0.0514 ± 0.0096 (0.0061) |
| `baseline-gam` − `baseline-lightgbm` | +0.0420 ± 0.0054 (0.0034) | +0.0306 ± 0.0034 (0.0021) | −0.1655 ± 0.0361 (0.0229) | −0.6066 ± 0.0532 (0.0338) | −0.5902 ± 0.0552 (0.0351) | −0.6661 ± 0.0837 (0.0532) |
| `baseline-lightgbm` − `baseline-glmm` | −0.0566 ± 0.0087 (0.0055) | +0.1114 ± 0.0220 (0.0140) | +0.1983 ± 0.0482 (0.0306) | +0.1009 ± 0.0186 (0.0118) | +0.1042 ± 0.0267 (0.0170) | +0.1050 ± 0.0333 (0.0212) |
| `baseline-lightgbm` − `family-prior` | +0.0032 ± 0.0245 (0.0156) | −0.0085 ± 0.0205 (0.0130) | +0.1725 ± 0.0572 (0.0363) | +0.1413 ± 0.0336 (0.0214) | +0.1444 ± 0.0398 (0.0253) | +0.1706 ± 0.0513 (0.0326) |
| `baseline-lightgbm` − `family-dictionary` | −0.0020 ± 0.0070 (0.0044) | +0.0048 ± 0.0043 (0.0027) | −0.0169 ± 0.0173 (0.0110) | −0.0034 ± 0.0203 (0.0129) | +0.0258 ± 0.0147 (0.0093) | +0.0339 ± 0.0181 (0.0115) |
:::

<!-- end table: base_open -->

**Levels 0 to 2.** The highest mean among the five baselines belongs to the GLM in `L0`
([0.9904]{.measured src="table:base_open"}), to the additive model in `L1`
([0.9817]{.measured src="table:base_open"}) and to the boosted model in `L2`
([0.8998]{.measured src="table:base_open"}). The truth is log-linear in `L0`, additive in `L1` and
has interactions in `L2`, so this order says that the generator and the fits work as intended. It is
not a finding about pricing. In `L2` the additive ceiling is
[0.7894]{.measured src="table:base_open"}: no member of the additive class of [Section 4](#score)
can have a higher mean on these test parts, with any amount of training data.

**Levels 3 and 4: the two flat models.** `baseline-glm` and `baseline-gam` have means of
[0.1514]{.measured src="table:base_open"} and [0.1626]{.measured src="table:base_open"} in `L3` and
of at most [0.0832]{.measured src="table:base_open"} in `L4` and `L4T`. The cause is estimation
error. With the default settings both models fit one free coefficient per vehicle model and one per
postcode, and a postcode has about [4.5]{.measured src="spec:12.7"} expected training claims. On the
tuning worlds of level 3 the same GLM without these two columns has a median Score of
[0.5866]{.measured src="spec:12.7"}, against [0.1323]{.measured src="spec:12.7"} with them. A
pricing actuary would group the levels, smooth them or apply credibility. The mixed model shrinks
the same effects and reaches [0.6683]{.measured src="table:base_open"},
[0.5693]{.measured src="table:base_open"} and [0.5388]{.measured src="table:base_open"}. The two low
rows are the price of an unpenalised coefficient per postcode, not a verdict on GLMs or additive
models.

**The boosted model and the additive ceiling.** In `L2` and `L3` the boosted model is above the
additive ceiling in every open world, with means of [0.8998]{.measured src="table:base_open"}
against [0.7894]{.measured src="table:base_open"} and of [0.7692]{.measured src="table:base_open"}
against [0.6683]{.measured src="table:base_open"}. In `L4` and `L4T` it is close to the ceiling:
[0.6734]{.measured src="table:base_open"} against [0.6781]{.measured src="table:base_open"} and
[0.6439]{.measured src="table:base_open"} against [0.6486]{.measured src="table:base_open"}, above
it in [3 of 8]{.measured src="table:base_open"} worlds of each cell. The distance is not a measure
of the interactions that the model found. At levels 3 and 4 the additive class has no vehicle model
and no postcode, while the boosted model reads both, as integer codes in category order. At level 4
the ceiling is computed from clean features, while the model reads defective records. The mixed
model shows the same effect without any interaction: in `L3` it lies above the linear ceiling of
[0.6128]{.measured src="table:base_open"}, because it reads the two columns that the linear class
leaves out.

**Severity and pure premium.** Only the GLM covers the severity, and it ignores the vehicle model
and the postcode, on which the true severity depends from level 3 on. For the pure premium the
product of the two GLMs has a higher mean than the boosted model in `L0`
([0.9894]{.measured src="table:base_open"} against [0.8166]{.measured src="table:base_open"}). In
`L2` the means are [0.7724]{.measured src="table:base_open"} and
[0.7931]{.measured src="table:base_open"}, less apart than one standard deviation over the worlds.
In the other cells the boosted model is higher. No class ceiling is available for these targets.

**Uncertainty.** Each entry was fitted once per task. The standard deviations in
[Table 4](#tbl-open-frequency) and [Table 5](#tbl-open-amounts) therefore mix the differences
between worlds with the noise of one training sample. [Table 6](#tbl-open-pairs) turns the open
results into the resolution of a comparison on the hidden worlds of a cell. For the five pairs
shown, the half-width of the [95 %]{.fixed src="table:base_open"} interval would lie between
[0.0021]{.measured src="table:base_open"} and [0.0532]{.measured src="table:base_open"}. It is
[0.0118]{.measured src="table:base_open"} to [0.0212]{.measured src="table:base_open"} for the
boosted model against the mixed model at levels 3 and 4.

## Family risk {#marks}

[Table 7](#tbl-prior) has the result of the rule R-FR1, [Table 8](#tbl-dictionary) that of R-FR2 and
the marks.

<!-- table: family_risk | producer: CLOSE | source: docs/spec.md §14.3.7; docs/decisions.md D-228 -->

::: {#tbl-prior}
Table: The rule R-FR1 (run W3 of the specification) on the 1000 family worlds 10000-10999 of each level. The limit is $S_\text{ref}$ minus 0.08, with $S_\text{ref}$ from the tuning worlds 0-19. The standard error is that of FR1 and takes the limit as given.

| Level | FR1 | Standard error | Median | Share of worlds above the limit | $S_\text{ref}$ (baseline) | Limit | FR1 minus limit | R-FR1 |
| ------- | -------- | ---------- | -------- | -------------- | -------------------------- | -------- | ---------- | -------- |
| 0 | 0.9177 | 0.0011 | 0.9243 | 0.681 | 0.9886 (`PoissonGLM`) | 0.9086 | 0.0090 | fails |
| 1 | 0.9508 | 0.0012 | 0.9620 | 0.919 | 0.9786 (`PoissonGAM`) | 0.8986 | 0.0522 | fails |
| 2 | 0.7338 | 0.0017 | 0.7366 | 0.048 | 0.8907 (`LightGBMPoisson`) | 0.8107 | −0.0769 | holds |
| 3 | 0.6225 | 0.0016 | 0.6233 | 0.178 | 0.7555 (`LightGBMPoisson`) | 0.6755 | −0.0531 | holds |
| 4 | 0.6393 | 0.0016 | 0.6403 | 0.882 | 0.6597 (`LightGBMPoisson`) | 0.5797 | 0.0597 | fails |
:::

::: {#tbl-dictionary}
Table: The rule R-FR2 (run W4 of the specification) on the 8 open tasks of each cell, and the resulting mark. R-FR2 holds when FR2 is at most −0.02. A cell is marked when one of the two rules fails.

| Cell | Dictionary model | Best fitted baseline | FR2 | Tasks in which the dictionary model scores higher | R-FR2 | R-FR1 | Mark `family-informative` |
| ------ | ----------- | ---------------------------- | --------- | ------------------ | -------- | -------- | ------------ |
| `L0` | 0.9358 | 0.9904 (`baseline-glm`) | −0.0546 | 0 of 8 | holds | fails | yes |
| `L1` | 0.9463 | 0.9817 (`baseline-gam`) | −0.0354 | 0 of 8 | holds | fails | yes |
| `L2` | 0.9166 | 0.8998 (`baseline-lightgbm`) | 0.0169 | 7 of 8 | fails | holds | yes |
| `L3` | 0.7727 | 0.7692 (`baseline-lightgbm`) | 0.0034 | 5 of 8 | fails | holds | yes |
| `L4` | 0.6476 | 0.6734 (`baseline-lightgbm`) | −0.0258 | 0 of 8 | holds | fails | yes |
| `L4T` | 0.6099 | 0.6439 (`baseline-lightgbm`) | −0.0339 | 0 of 8 | holds | fails | yes |
:::

<!-- end table: family_risk -->

**The prior without data.** R-FR1 fails at levels 0, 1 and 4 and holds at levels 2 and 3, as it did
on the tuning worlds (D-228). [Figure 3](#fig-family-prior) shows how far FR1 is from the limit of
each level. At level 1 a prediction that uses no claim of the task and only the true
total scores [0.9508]{.measured src="table:family_risk"} on average, against
[0.9786]{.measured src="table:family_risk"} for the best fitted baseline. The smallest distance
between FR1 and a limit is [0.0090]{.measured src="table:family_risk"}, at level 0, which is 8
standard errors of FR1. That standard error takes the limit as exact, although the limit rests on 20
tuning worlds.

<!-- figure: family_prior | source: docs/paper/tables/family_risk.md -->
![What a prediction reaches that uses the code and the true total of a world, but no single claim.
The dot is FR1, the mean Score of the family prior over 1000 worlds of the level. The black line is
the limit of the rule R-FR1. The diamond is the best fitted baseline, a mean over the 20 tuning
worlds 0-19. The grey bar between them is the margin of [0.08]{.fixed src="spec:14.3.4"}. The rule
holds when the dot is to the left of the black line. The rows are levels and not the cells of the
suite, which have other worlds. The standard error of FR1 is at most
[0.0017]{.measured src="table:family_risk"}, which is less than the size of the dot. The axis does not
start at 0.](figures/family_prior.svg){#fig-family-prior
alt="One row per level with a dot for the family prior and a bar from the limit to the best fitted
baseline. The dot lies inside the bar at levels 0, 1 and 4, just inside at level 0. At levels 2 and
3 it lies clearly to the left of the bar."}

At level 4 the comparison favours the prior. FR1 is computed with the true total and the clean
features, while the baselines are fitted to defective records and predict from them. The entry
`family-prior` of the suite sees what the other entries see: it takes its total from the training
claims and reads the defective records. FR1 is [0.6393]{.measured src="table:family_risk"} at level
4, and the entry has a mean of [0.5291]{.measured src="table:base_open"} in `L4`,
[0.1444]{.measured src="table:base_open"} below the boosted model. The mark of the two cells of
level 4 therefore says what the code predicts from clean features, not what an entrant reaches with
the published files. The rule was fixed in this form before the run and was not changed.

**The prior with data.** R-FR2 fails in `L2` and `L3`. In `L2` the dictionary model has a higher
Score than the best fitted baseline in [7 of 8]{.measured src="table:family_risk"} tasks, and FR2 is
[0.0169]{.measured src="table:family_risk"}; the eight paired differences have a standard deviation
of [0.0173]{.measured src="table:base_open"}. In `L3` FR2 is
[0.0034]{.measured src="table:family_risk"}, with [5 of 8]{.measured src="table:family_risk"} tasks
in favour of the dictionary model and a standard deviation of
[0.0203]{.measured src="table:base_open"}. This does not show that the dictionary model is better
there; it shows that the baseline is not ahead by the required margin. In `L4` the rule holds
narrowly, with FR2 [-0.0258]{.measured src="table:family_risk"} against the limit
[-0.02]{.fixed src="spec:14.3.4"}, and the eight paired differences have a standard deviation of
[0.0147]{.measured src="table:base_open"}. The mark of that cell does not depend on this, because
R-FR1 fails at level 4.

**The marks.** All six cells carry the mark `family-informative` (D-234). The mark was designed to
separate cells in which knowledge of the generator helps from cells in which it does not; D-170
expected level 0 to stay unmarked. It separates nothing now. It is a statement about the whole
suite: a high Score in any cell can come from knowledge of the generator instead of the data.

**What the rules depend on.** $S_\text{ref}$ is the best of three or four models with fixed
settings. A stronger fitted baseline would raise it and could turn a failed rule into one that
holds. The verdict of R-FR1 for `L4T` is that of level 4, judged on the random split. The two
margins have no source. The numbers in [Table 7](#tbl-prior) and [Table 8](#tbl-dictionary) are the
result; the words "holds" and "fails" are a convention on top of them.

## The wider family: a negative result {#wider-family}

[Table 9](#tbl-wider-prior) gives FR1 on the tuning worlds 0-99 for the family of insbench
("adopted") and for the wider family in its two tuning passes, with what each level failed in the
second and last pass (specification §14.2 and §14.3.7).

::: {#tbl-wider-prior}
Table: FR1 on the tuning worlds 0-99, for the family of insbench ("adopted") and for the wider family in its two tuning passes.

| Level | FR1, adopted | FR1, wider, pass 1 | FR1, wider, pass 2 | Failed or missing in pass 2 |
| ------- | ------------ | ------------ | ------------ | ------------------------------------------------ |
| 0 | [0.9144]{.measured src="spec:14.3.7"} | [0.7148]{.measured src="spec:14.3.7"} | [0.9357]{.measured src="spec:14.3.7"} | drift margin of [3.82]{.measured src="spec:14.2"} noise standard deviations in one of twenty worlds, where 4 were required |
| 1 | [0.9541]{.measured src="spec:14.3.7"} | [0.8904]{.measured src="spec:14.3.7"} | [0.9210]{.measured src="spec:14.3.7"} | effect of bonus-malus large enough in a share of [0.90]{.measured src="spec:14.2"} of the worlds, where [95 %]{.fixed src="spec:14.2"} were required; additive minus linear too small in two of a hundred worlds |
| 2 | [0.7329]{.measured src="spec:14.3.7"} | [0.6462]{.measured src="spec:14.3.7"} | [0.7049]{.measured src="spec:14.3.7"} | none |
| 3 | [0.6202]{.measured src="spec:14.3.7"} | [0.5491]{.measured src="spec:14.3.7"} | [0.6041]{.measured src="spec:14.3.7"} | three of the level criteria were not measured |
| 4 | [0.6380]{.measured src="spec:14.3.7"} | [0.5670]{.measured src="spec:14.3.7"} | [0.6214]{.measured src="spec:14.3.7"} | severity GLM: drop of at least 4 noise standard deviations in only [3 of 20]{.measured src="spec:14.2"} worlds, smallest [1.41]{.measured src="spec:14.2"}; one check not measured |
:::

The constants of the first pass lowered FR1 at every level and failed the realism checks at every
level. The constants of the second pass met the realism checks at four of the five levels and
brought FR1 back near the values of the adopted family, at level 0 above it. Level 0 then failed a
criterion of the level, and the rule fixed in advance ended the experiment. The runs of level 3 were
stopped at that point, so level 3 has no verdict.

[Table 10](#tbl-wider-dictionary) gives FR2 on the tuning tasks 0-19 (D-229). Its last three columns
hold an *estimated reach of the code*, which the specification calls the second line. It is not the
Score of a model. It is the ceiling of a class with additive terms and with the main patterns of
what additive terms miss in 99 other worlds, less an assumed cost of
[0.00025]{.fixed src="decisions:D-229"} for each parameter, at level 4 on clean features. The cost
is provisional. In the adopted family the estimate lies above every fitted model at levels 2 to 4
and may indicate there what a better use of the code could reach. It is not an upper bound: at
levels 0 and 1, and at levels 2 and 3 of the wider family, fitted models lie above it. At levels 0
and 1 it says nothing about the code. The additive terms hold the whole truth there, so the ceiling
is 1, and the number, which is the same in all six places, is one minus the assumed cost.

::: {#tbl-wider-dictionary}
Table: FR2 on the tuning tasks 0-19 and the estimated reach of the code, for the same two families.

| Level | Dictionary model, adopted | FR2, adopted | FR2, wider, pass 1 | FR2, wider, pass 2 | Reach of the code, adopted | Reach of the code, wider, pass 1 | Reach of the code, wider, pass 2 |
| ------- | ------------ | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| 0 | [0.9267]{.measured src="decisions:D-229"} | [-0.0620]{.measured src="decisions:D-229"} | [-0.0629]{.measured src="decisions:D-229"} | [-0.0587]{.measured src="decisions:D-229"} | [0.9287]{.measured src="decisions:D-229"} | [0.9287]{.measured src="decisions:D-229"} | [0.9287]{.measured src="decisions:D-229"} |
| 1 | [0.9439]{.measured src="decisions:D-229"} | [-0.0347]{.measured src="decisions:D-229"} | [-0.0360]{.measured src="decisions:D-229"} | [-0.0351]{.measured src="decisions:D-229"} | [0.9287]{.measured src="decisions:D-229"} | [0.9287]{.measured src="decisions:D-229"} | [0.9287]{.measured src="decisions:D-229"} |
| 2 | [0.9130]{.measured src="decisions:D-229"} | [0.0223]{.measured src="decisions:D-229"} | [0.0046]{.measured src="decisions:D-229"} | [0.0021]{.measured src="decisions:D-229"} | [0.9209]{.measured src="decisions:D-229"} | [0.8498]{.measured src="decisions:D-229"} | [0.8530]{.measured src="decisions:D-229"} |
| 3 | [0.7572]{.measured src="decisions:D-229"} | [0.0017]{.measured src="decisions:D-229"} | [-0.0073]{.measured src="decisions:D-229"} | [-0.0095]{.measured src="decisions:D-229"} | [0.7741]{.measured src="decisions:D-229"} | [0.7080]{.measured src="decisions:D-229"} | [0.7165]{.measured src="decisions:D-229"} |
| 4 | [0.6339]{.measured src="decisions:D-229"} | [-0.0258]{.measured src="decisions:D-229"} | [-0.0435]{.measured src="decisions:D-229"} | [-0.0489]{.measured src="decisions:D-229"} | [0.7666]{.measured src="decisions:D-229"} | [0.7030]{.measured src="decisions:D-229"} | [0.7129]{.measured src="decisions:D-229"} |
:::

**What was lost.** The decision that dropped the wider family said that little was given up (D-217).
It looked at FR1 only, and FR2 of the adopted family had not been measured at that time. The later
measurement corrects this (D-229). By FR2 the wider family was the better one at levels 2 to 4: the
dictionary model gained less on the baselines there, by
[0.018 to 0.020]{.measured src="decisions:D-229"} at level 2, by
[0.009 to 0.011]{.measured src="decisions:D-229"} at level 3 and by
[0.018 to 0.023]{.measured src="decisions:D-229"} at level 4, and the estimated reach of the code
was [0.05 to 0.07]{.measured src="decisions:D-229"} lower. The suite thus gives up some protection
against readers of the code. FR2 had no part in the rule that ended the experiment, so the decision
stands.

Three remarks limit this reading. Most of the change in FR2 comes from higher Scores of the
baselines in the wider family and not from lower Scores of the dictionary model: at level 3 the
dictionary model has [0.7689]{.measured src="spec:14.3.7"} and [0.7789]{.measured src="spec:14.3.7"}
in the two passes, against [0.7572]{.measured src="spec:14.3.7"} in the adopted family. The fall of
the estimated reach says little at levels 2 and 3, because in the wider family the dictionary model
is itself above it: at level 2 it has [0.9073]{.measured src="spec:14.3.7"} and
[0.9097]{.measured src="spec:14.3.7"}, against [0.8498]{.measured src="spec:14.3.7"} and
[0.8530]{.measured src="spec:14.3.7"}. And the differences in FR2 rest on twenty worlds per family,
without a recorded standard error.

**What was not lost.** R-FR2 failed at levels 2 and 3 in the wider family too, in both passes. With
the constants of the first pass R-FR1 held at every level, but these are the constants that failed
the realism checks at every level. With those of the second pass R-FR1 failed at levels 0, 1 and 4,
the same levels as in the adopted family (specification §14.3.7). At levels 2 to 4 the wider family
would have made knowledge of the generator less useful, not useless. The result holds for this wider
family and these constants. It does not say that no wider family can meet the criteria.

## Hidden cells {#hidden-cells}

The scoring workflow scored the seven reference entries on 2026-12-27 (UTC), before the leaderboard
was opened to participants (D-247). [Table 11](#tbl-hidden-frequency) and
[Table 12](#tbl-hidden-amounts) hold these seven rows as the leaderboard published them, and no
entry of an outside participant. [Table 13](#tbl-differences) compares them with the open tasks, and
[Table 14](#tbl-exceptions) lists the largest differences. The table on the project site
([Section 13](#availability)) is the authoritative one; `docs/results/suite-2027.1-hidden.md` names
the commit of the ledger and the two scoring runs.

<!-- table: hidden | producer: LB | source: docs/results/suite-2027.1-hidden.md -->

::: {#tbl-hidden-frequency}
Table: Frequency Scores of the reference entries on the hidden tasks of `suite-2027.1`, as the leaderboard publishes them: mean ± standard deviation over the 12 hidden worlds of a cell, to two decimals. A Score below 0 counts as 0; (n*) is the number of worlds in which that happened.

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| `baseline-null` | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) |
| `baseline-glm` | 0.99 ± 0.00 | 0.78 ± 0.08 | 0.72 ± 0.03 | 0.12 ± 0.07 (1*) | 0.02 ± 0.04 (6*) | 0.01 ± 0.02 (9*) |
| `baseline-gam` | 0.97 ± 0.00 | 0.97 ± 0.04 | 0.74 ± 0.02 | 0.13 ± 0.08 (1*) | 0.06 ± 0.06 (3*) | 0.02 ± 0.03 (5*) |
| `baseline-lightgbm` | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.90 ± 0.01 | 0.77 ± 0.03 | 0.66 ± 0.02 | 0.65 ± 0.02 |
| `baseline-glmm` | 0.99 ± 0.00 | 0.78 ± 0.08 | 0.72 ± 0.03 | 0.65 ± 0.03 | 0.54 ± 0.03 | 0.54 ± 0.03 |
| `family-prior` | 0.90 ± 0.07 | 0.93 ± 0.10 | 0.76 ± 0.02 | 0.60 ± 0.05 | 0.52 ± 0.05 | 0.52 ± 0.05 |
| `family-dictionary` | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.92 ± 0.03 | 0.77 ± 0.03 | 0.64 ± 0.02 | 0.61 ± 0.02 |
:::

::: {#tbl-hidden-amounts}
Table: Severity and pure premium on the same tasks, in the same form. The Score of `baseline-null` is 0 in every cell and is left out.

| Target | Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| -------------- | ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| severity | `baseline-glm` | 0.96 ± 0.01 | 0.84 ± 0.03 | 0.72 ± 0.03 | 0.61 ± 0.03 | 0.43 ± 0.07 | 0.36 ± 0.08 |
| pure premium | `baseline-glm` | 0.99 ± 0.00 | 0.82 ± 0.04 | 0.79 ± 0.03 | 0.40 ± 0.04 | 0.26 ± 0.06 | 0.26 ± 0.04 |
| pure premium | `baseline-lightgbm` | 0.81 ± 0.03 | 0.89 ± 0.01 | 0.79 ± 0.02 | 0.68 ± 0.03 | 0.51 ± 0.04 | 0.50 ± 0.05 |
:::

::: {#tbl-differences}
Table: Mean Score over the 8 open worlds minus mean Score over the 12 hidden worlds; a plus sign means a lower Score on the hidden worlds. In brackets the same difference in standard errors, from the two standard deviations over worlds.

| Target | Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| -------------- | ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| frequency | `baseline-glm` | 0.00 (+0.6) | +0.06 (+2.4) | −0.02 (−1.0) | +0.03 (+1.0) | +0.03 (+1.2) | −0.01 (−1.4) |
| frequency | `baseline-gam` | +0.01 (+3.8) | +0.01 (+1.0) | −0.01 (−0.4) | +0.03 (+0.9) | +0.02 (+0.7) | 0.00 (+0.2) |
| frequency | `baseline-lightgbm` | 0.00 (+0.9) | 0.00 (+0.3) | 0.00 (0.0) | 0.00 (−0.1) | +0.01 (+0.9) | −0.01 (−0.6) |
| frequency | `baseline-glmm` | 0.00 (+0.6) | +0.06 (+2.4) | −0.02 (−1.0) | +0.02 (+1.8) | +0.03 (+2.3) | 0.00 (−0.1) |
| frequency | `family-prior` | +0.03 (+1.4) | +0.03 (+1.0) | −0.03 (−1.5) | +0.03 (+1.3) | +0.01 (+0.4) | −0.05 (−2.1) |
| frequency | `family-dictionary` | +0.01 (+1.4) | 0.00 (−1.0) | 0.00 (−0.3) | 0.00 (+0.2) | +0.01 (+0.6) | 0.00 (0.0) |
| severity | `baseline-glm` | 0.00 (−0.3) | +0.01 (+0.8) | −0.01 (−1.1) | −0.02 (−2.0) | +0.02 (+0.7) | +0.05 (+1.6) |
| pure premium | `baseline-glm` | 0.00 (−0.5) | +0.03 (+2.3) | −0.02 (−1.1) | −0.01 (−0.8) | +0.04 (+1.8) | 0.00 (−0.2) |
| pure premium | `baseline-lightgbm` | +0.01 (+0.5) | 0.00 (+0.8) | 0.00 (+0.2) | −0.01 (−1.2) | +0.01 (+0.3) | −0.01 (−0.5) |
:::

::: {#tbl-exceptions}
Table: The differences of more than two standard errors. The last column is the range that is left when the hidden mean and the hidden standard deviation are each up to 0.005 away from the printed number.

| Target | Entry | Cell | Hidden | Open | Open − hidden | In standard errors | Range given the rounding |
| -------------- | ---------------------- | ------ | -------------- | ------------------ | ---------- | ---------- | ---------------- |
| frequency | `baseline-glm` | L1 | 0.78 ± 0.08 | 0.8397 ± 0.0244 | +0.06 | +2.42 | +2.1 to +2.8 |
| frequency | `baseline-gam` | L0 | 0.97 ± 0.00 | 0.9758 ± 0.0043 | +0.01 | +3.82 | +0.4 to +7.1 |
| frequency | `baseline-glmm` | L4 | 0.54 ± 0.03 | 0.5693 ± 0.0255 | +0.03 | +2.34 | +1.8 to +3.0 |
| frequency | `family-prior` | L4T | 0.52 ± 0.05 | 0.4732 ± 0.0488 | −0.05 | −2.08 | −2.4 to −1.8 |
| severity | `baseline-glm` | L3 | 0.61 ± 0.03 | 0.5885 ± 0.0170 | −0.02 | −2.04 | −2.8 to −1.4 |
| pure premium | `baseline-glm` | L1 | 0.82 ± 0.04 | 0.8509 ± 0.0197 | +0.03 | +2.29 | +1.8 to +2.9 |
:::

6 of 51 differences are larger than two standard errors. In `L0` to `L2` `baseline-glmm` is the same model as `baseline-glm` and is counted once.

<!-- end table: hidden -->

**Open and hidden means.** The two parts of a cell hold different worlds of the same level.
[Figure 4](#fig-hidden-scores) shows their frequency Scores side by side. Most of
the means agree within what 8 and 12 worlds allow: [6 of 51]{.measured src="table:hidden"}
differences are larger than two standard errors, where chance alone would give about three. The
differences share their worlds, so they are not independent, and this is no test. For five of the
six the rounding of the hidden numbers matters. The largest one in standard errors,
[+3.82]{.measured src="table:hidden"} for the additive model in `L0`, can be as small as
[+0.4]{.measured src="table:hidden"}, because the hidden mean and its standard deviation are known
to two decimals only. One difference is larger than two standard errors whatever the rounding: that
of the GLM in `L1`, with a mean of [0.78]{.measured src="table:hidden"} on the hidden worlds against
[0.8397]{.measured src="table:hidden"} on the open ones, [+2.42]{.measured src="table:hidden"}
standard errors.

<!-- figure: hidden_scores | source: docs/paper/tables/hidden.md; docs/paper/tables/base_open.md -->
![Frequency Scores of the reference entries by cell. A dot is the mean over the 12 hidden worlds, a
diamond the mean over the 8 open worlds. The whiskers reach one standard deviation over the worlds to
each side. They show how much the worlds differ and are not standard errors: the standard error of a
mean is about three times smaller. A whisker can pass 0 or 1, although no Score that is counted does.
Where no whisker is visible, it is shorter than the mark. The entry `baseline-null` is 0 everywhere
and is left out.](figures/hidden_scores.svg){#fig-hidden-scores
alt="Six panels, one per cell, with a row per entry. In most rows the hidden and the open mean lie
close together. In L1 the hidden mean of the GLM lies visibly below the open one, and the whiskers
of the GLM and of the family prior are long on the hidden worlds. In L3, L4 and L4T the flat GLM and
the additive model lie near 0 and all other entries near the middle or above."}

**Spread over the worlds.** In `L1` three models vary much more over the hidden worlds than over the
open ones. The standard deviation is [0.08]{.measured src="table:hidden"} against
[0.0244]{.measured src="table:base_open"} for the GLM, [0.04]{.measured src="table:hidden"} against
[0.0022]{.measured src="table:base_open"} for the additive model and
[0.10]{.measured src="table:hidden"} against [0.0216]{.measured src="table:base_open"} for the
family prior. In other cells the hidden worlds vary less, for example
[0.02]{.measured src="table:hidden"} against [0.0590]{.measured src="table:base_open"} for the
family prior in `L2`. We looked for a fault in the way hidden worlds are drawn and found
none: the family prior has the same distribution of Scores on
[600]{.measured src="decisions:D-247"} other worlds with 128-bit seeds as on
[1000]{.measured src="decisions:D-247"} worlds with small seeds. A spread as large as that of the
family prior in `L1` occurs in about [0.3 %]{.measured src="decisions:D-247"} of the draws of twelve
worlds from this family. The Scores of single hidden worlds are not published, so the numbers do not
say whether one world or several made the difference.

This matters for the resolution. The spread of a difference between two entries is at least the
difference of their spreads. The boosted model has a hidden spread of
[0.01]{.measured src="table:hidden"} in `L1`, so its difference to the GLM varies there by more than
the [0.0220]{.measured src="table:base_open"} of the open worlds. The half-width of
[0.0140]{.measured src="table:base_open"} in [Table 6](#tbl-open-pairs), in the row of the boosted
and the mixed model, which is the GLM in `L1`, is therefore too small.

**The two family rows.** On the hidden worlds of `L1` the family prior has a mean of
[0.93]{.measured src="table:hidden"} and the boosted model one of
[0.95]{.measured src="table:hidden"}. On the open worlds the prior was ahead. Both differences are
small against the spread of the prior. The dictionary model has the highest mean in `L2`,
[0.92]{.measured src="table:hidden"}, and in `L3` the same mean as the boosted model,
[0.77]{.measured src="table:hidden"}. The marks of the cells were set before the hidden tasks were
scored and are not judged again.

## Reproducibility across platforms {#platforms}

The data are the product of insbench, so the same call has to give the same data on another
computer. A *golden snapshot* is a small generated portfolio that was stored once; a test generates
it again and compares the two. A *digest* is a short fingerprint of a column of data. The digests of
27 small portfolios from all levels are frozen for version 1 of the package (D-188), and the
manifest of a suite holds the digests of all its tasks. Integers, categories and dates have to agree
exactly, and other numbers within a relative tolerance of [1e-10]{.fixed src="spec:14.11.2"}.
[Table 15](#tbl-platforms) lists the comparisons.

<!-- table: reproducibility | producer: REL | source: docs/release-records/1.0.0.md; docs/acceptance.md; docs/spec.md §14.13.2 -->

::: {#tbl-platforms}
Table: Where the data of insbench 1.0.0 were generated again and compared. G2 and G5 are gates of the release: runs of GitHub Actions on the tagged commit `814fdd4`, on the machines `ubuntu-24.04`, `macos-15`, `windows-2025`. The three local checks were made before the release, on commit `43d37a8`; they do not stand in for a gate.

| Check | System | Python | numpy | What was compared | Result |
| -------- | ----------------- | ---------- | ------------- | ---------------------------------- | ------------------ |
| G2 | Linux, macOS, Windows | 3.11 | 2.1 (lowest) | every golden snapshot and the frozen digests of version 1 | green |
| G2 | Linux, macOS, Windows | 3.13 | 2.2, 2.3, 2.4 | every golden snapshot and the frozen digests of version 1 | green |
| G2 | Linux, macOS, Windows | 3.14 | 2.5 (newest) | every golden snapshot and the frozen digests of version 1 | green |
| G5 | Linux, macOS, Windows | 3.11, 3.14 | 2.1, 2.5 | the 48 open tasks of `suite-2027.1` built again; the digest of every column against the manifest | green, 0 mismatches |
| G5 | Linux | 3.12.15 | 2.5.3 | the 72 hidden tasks of `suite-2027.1` built again; the digest of every column against the manifest | green, 0 mismatches |
| local 1 | macOS on arm64 | 3.11 | 2.1.0 | the whole fast suite | 7271 passed, 164 skipped |
| local 2 | macOS on arm64 | 3.13 | 2.2, 2.3, 2.4 | the frozen-data tests | 444 passed on each |
| local 3 | macOS, x86-64 build under emulation | 3.12 | 2.5.5 | the frozen-data tests | 444 passed |
:::

The runs: [51879718363](https://github.com/sobsobsobsobsob/insbench/actions/runs/51879718363) for G2, [51879718353](https://github.com/sobsobsobsobsob/insbench/actions/runs/51879718353) for the open tasks of G5 and [51879782890](https://github.com/sobsobsobsobsob/insbench/actions/runs/51879782890) for the hidden ones.

<!-- end table: reproducibility -->

**What was compared.** Before a release is tagged, a list of checks has to be green, the *gates* of
the specification (§14.13.5). Gate G2 generated the snapshots again on three systems with every
numpy release from [2.1 to 2.5]{.fixed src="decisions:D-210"} that the package lists as verified.
Gate G5 built the open tasks of the suite again on the same systems, at both ends of that range. No
difference was found in the data. The three local checks came first. The first of them ran the whole
suite of fast tests, which every change of the code has to pass, the two others only the tests of
the frozen data. They found no difference either, but they do not replace a gate.

**What the table does not show.** Five limits remain.

- The 72 hidden tasks need the secret key. They were built and checked on Linux only, in the pinned
  environment of the workflow that has the key.
- The tolerance rests on these comparisons. It is not proven for every world (specification §14.11.2).
- The record names the systems and the versions. It does not say which vector instructions (AVX2,
  AVX-512) the processors used.
- The table is about the columns of the data and not about the cards of the tasks
  ([Appendix C](#card)). On macOS the full check of the published files in insbench 1.0.0
  (`insbench suite verify --full`) reports a difference in the card of
  [40 of the 48]{.measured src="decisions:D-244"} open tasks. Most of the numbers in question are
  zero up to rounding; in four cards a small coefficient differs by a little more than the
  tolerance. The data of these tasks agree. The check has been repaired in the repository since
  (D-245).
- The Score of a fitted model also depends on the versions of the libraries that fit it.

# Discussion {#discussion}

**What a benchmark with a readable generator can show.** On insbench the distance of a prediction
from the truth is known without sampling noise from the test claims. The ceilings say, at levels 0
to 2, how much of a shortfall belongs to a model class and how much to estimation. A method can be
tested for whether it recovers a known structure at a known sample size, and the cost of a data
defect can be measured against the same task without the defect. Two methods can be compared on the
same worlds with a stated resolution. These statements concern a method under a known truth. They
stay valid when everybody can read the generator.

**What it cannot show.** A high Score does not show that a method learned it from the data of the
task. Hidden seeds keep the truth of a world from being looked up. They do not hide the family. On
the open tasks an entry that uses the code comes in every cell within
[0.06]{.measured src="decisions:D-234"} of the best fitted baseline, and in two cells it has a
higher mean Score (D-234). Not all of this is owed to the code. `family-dictionary` is also fitted
to the claims of the task, and in `L0` and `L1` it takes nothing from other worlds. `family-prior`,
which uses the code and hardly anything else, is close to the best fitted baseline in `L0`
([0.9306]{.measured src="table:base_open"} against [0.9904]{.measured src="table:base_open"}) and in
`L1`, which the next paragraph takes up. In the other four cells it is
[0.1413]{.measured src="table:base_open"} to [0.1725]{.measured src="table:base_open"} below the
boosted model. The tracks ask entrants to declare what they used, but no code is run and a
declaration cannot be checked. A ranking on insbench is a ranking of methods on one constructed
family, among entrants who may know that family.

**Why the Score needs the two family rows.** The zero of the Score is the best constant prediction.
Everything that the worlds of a level share is therefore credited to an entry as if the entry had
learned it. On the open tasks of `L1` the entry `family-prior` has a mean of
[0.9595]{.measured src="table:base_open"}, and it uses no claim of the task except their total. The
best fitted baseline has [0.9817]{.measured src="table:base_open"}. The boosted model, trained on
the 160 000 policies of the training part, has [0.9511]{.measured src="table:base_open"}, and the
paired difference of [-0.0085]{.measured src="table:base_open"} is smaller than its standard
deviation of [0.0205]{.measured src="table:base_open"}; on the hidden tasks the boosted model is the
one ahead ([Section 9.4](#hidden-cells)). Read alone, a Score of this size looks close to perfect.
Read next to the prior, it says that the fitted model reached what the code of the generator already
gives. The prior row marks what the code gives without data, and the dictionary row what the code
and the data give together with one simple method. An entry that uses the code has to be read
against the dictionary row, not against the fitted baselines: in `L2` it can exceed every fitted
baseline and still add nothing to [0.9166]{.measured src="table:base_open"}. The dictionary row is
no upper bound either. By the estimated reach of the code in [Table 10](#tbl-wider-dictionary) a
better use of it might bring more at levels 2 to 4.

**What the baseline table does not say.** [Table 4](#tbl-open-frequency) does not rank GLMs,
additive models, mixed models and boosted trees for pricing.

- The settings are the defaults of the library and were not tuned for the suite.
- The GLM and the additive model are flat models at levels 3 and 4 ([Section 9.1](#open-tasks)).
  Grouping, credibility and hand-made interactions, which are ordinary actuarial practice, are
  absent.
- The components of the truth are the building blocks for which the model classes were made. A model
  is favoured where its class holds the truth, and that follows from the construction.
- Cells cannot be compared with each other. The fall from `L3` to `L4` is not the cost of the
  defects, because the worlds and the attainable signal differ. The cost of the defects was measured
  on matched tasks with and without them; the smallest drop over six models and twenty worlds was
  [0.033]{.measured src="table:acceptance"} ([Section 5](#levels)).

**Resolution with 12 hidden worlds.** Whether twelve worlds separate two entries depends on the
pair. On the open tasks the boosted model and the mixed model differ in `L3` by
[0.1009]{.measured src="table:base_open"}, with a half-width of
[0.0118]{.measured src="table:base_open"}. The boosted model and the dictionary model differ there
by [-0.0034]{.measured src="table:base_open"}, with a half-width of
[0.0129]{.measured src="table:base_open"}; twelve worlds do not settle a difference of that size.
The hidden means in `L3` fit this: [0.77]{.measured src="table:hidden"} for the boosted model,
[0.77]{.measured src="table:hidden"} for the dictionary model and
[0.65]{.measured src="table:hidden"} for the mixed model. Three weaknesses remain. The half-widths
assume that the hidden worlds vary like the open ones, which three models did not do in `L1`
([Section 9.4](#hidden-cells)), and their standard deviations come from eight worlds and one fit per
world. Close variants of one model vary less between worlds than models of different kinds, so the
half-widths above do not carry over to them. And a paired comparison needs the Score of every world,
which the leaderboard does not publish for hidden cells: its reader sees a mean and a standard
deviation to [0.01]{.fixed src="spec:14.8.2"} (specification §14.8.2). Differences of
[0.01 to 0.02]{.measured src="spec:14.8.7"} between two entries are not evidence: twelve worlds
leave them open, and many submissions can add as much ([Section 8](#leaderboard)). The generator can
make any number of further open worlds, and a finer comparison is possible there, outside the
leaderboard.

**No real portfolio.** insbench has not been validated on a real portfolio. The checks of this text
are internal: the generator does what its specification says, and the levels have the structure that
they claim. Whether the order of two methods on insbench agrees with their order on the data of an
insurer is an open question. This work does not address it, and nothing in the tables above should
be read as an answer.

# Reproducibility and versioning {#reproducibility}

From 1.0.0 insbench follows Semantic Versioning [@semver] with a data clause: within a major
version the same call with integer seeds returns the same data in a verified environment, integer,
categorical and date columns bit for bit and floating-point columns within a relative tolerance of
[1e-10]{.fixed src="spec:14.11.2"} (specification §14.11.2). [Section 9.5](#platforms) lists the
comparisons behind this promise. numpy may change the stream of a
distribution in a feature release [@kern2018nep19], so the package lists the numpy feature releases
on which the golden snapshots were verified and warns once outside them. A generator bug whose fix
would change data is not fixed within a major version; it is listed as an erratum. Four version
axes are kept apart: the package, the card schema, the suite identifier and the leaderboard rules.
The data of `suite-2027.1` are fixed by its published files and manifest, so a later package of the
same major version still regenerates the open half, and the hidden half is checked by the digests
of the manifest.

# Limitations {#limitations}

The page `docs/limitations.md` of the repository has the full list; these are the main points.

1. **The family.** Every world of a level shares one skeleton, and participants can read it in the
   code. All six cells of the suite carry the mark `family-informative`. A wider family was tried
   and not adopted, which gave up some protection at levels 2 to 4. What remains are the mark, the
   declared tracks and the two family rows. They show the problem and do not remove it.
2. **The critique of simulated benchmarks.** The components of the truth are a linear part, additive
   shapes and pairwise products, so a GLM, an additive model and a boosted model each meet a level
   built for their class [@curth2021doing]. The ceilings make this explicit.
3. **No validation on real data.** No model was compared on a real portfolio, and no result of this
   text says how a method performs on one. No review of the generator by practising actuaries has
   taken place.
4. **Constants.** Most constants of the generator have no source. In the calibration record at the
   start of stage v1.0, [2]{.measured src="spec:14.12.6"} rows are sourced,
   [74]{.measured src="spec:14.12.6"} are design choices with the status "frozen, no source", and
   [3]{.measured src="spec:14.12.6"} are not calibrated (specification §14.12.6). The only numbers
   taken from data are nine aggregates of freMTPL2 [@dutang2018casdatasets], computed locally; they
   serve the data defects, not the frequency, the severity or the relativities (D-132). The owner
   froze all constants as they are, so another value needs a new major version and a new suite
   (D-177). The driver-age shape of level 1 is exaggerated on purpose, and level 4 is a stress test.
5. **Scope.** One line of business; one period per policy, with no renewals and no cancellations;
   exposure independent of the features; clean claims. The effects on the severity have the
   directions of those on the frequency, except for the density, a choice without a source (D-065).
6. **Scores.** Scores are not comparable across levels, sample sizes, targets or suites, and they
   are unbounded below; the floor of the leaderboard biases a cell mean upward for weak models
   (specification §14.8.3). Class ceilings exist for the frequency only.
7. **Registration.** The worlds and rules were registered in the decision log of the project before
   they were used. The criteria of levels 0 to 2 replaced a first one after a run on the same worlds
   ([Section 5](#levels)). No outside party has verified the dates, and the same project wrote the
   generator, the rules and the baselines. The margins of the two family rules have no source.
8. **Hidden truth.** The secrecy of a hidden sample rests on keyed streams and on HMAC-SHA-256, with
   the three residual channels of [Section 7](#suite), and the protection of the truth against
   adaptive submissions is a protocol whose effect is estimated, not proven. It has not met a real
   participant.
9. **Reproducibility** is promised for the verified environments only: Linux and Windows on x86-64
   and macOS on arm64, with the numpy releases that the package lists. The comparisons of
   [Section 9.5](#platforms) support the promise for these environments and do not prove it for
   every world. The hidden tasks were built again on Linux only. Two measured values of the
   acceptance are recorded as met without the number: the mean severity of v0.2 and the claim
   frequency of level 3 in v0.3 ([Section 5](#levels)).
10. **Baselines.** The baselines use fixed settings of the library; they are reference points, not
    tuned competitors. No neural network and no tabular foundation model is among them, and only the
    GLM covers the severity.

# Availability {#availability}

The source code is under the MIT licence and generated data are dedicated to the public domain under
`CC0-1.0` (the files `LICENSE` and `DATA_LICENSE` of the repository). insbench 1.0.0 is on PyPI and
`suite-2027.1` is published, both since 2026-12-26 (D-244). The addresses are:

- the repository, with the specification, the decision log and the results pages in `docs/`:
  <https://github.com/sobsobsobsobsob/insbench>;
- the package:
  <https://pypi.org/project/insbench/>;
- the files of the suite:
  <https://github.com/sobsobsobsobsob/insbench/releases/tag/suite-2027.1>;
- the documentation, with the guides for participants:
  <https://sobsobsobsobsob.github.io/insbench/>;
- the leaderboard:
  <https://sobsobsobsobsob.github.io/insbench/leaderboard/>.

The definition of `suite-2027.1` and the digests of its 48 open and 72 hidden tasks are part of the
package. The leaderboard of `suite-2027.1` is open and takes entries as pull requests
([Section 8](#leaderboard)); the branch `leaderboard-data` of the repository holds the records of
its results. Where the code, the suite and this text are archived, and under which identifiers, is
decided by the owner at publication. An open task of the suite is reproduced by one call with the
seeds that the suite definition records for it, for example
`make_task(2, n_policies=200_000, dgp_seed=27102003, seed=27102503)` followed by
`.split("random", 0.2)` (specification §14.4).

# References {-}

::: {#refs}
:::

# Appendix A. Notation {#notation -}

[Table 16](#tbl-symbols) lists the symbols of the formulas, [Table 17](#tbl-names) the names that
are not explained at every place where they occur. The last column names the section that defines
them.

::: {#tbl-symbols}
Table: Symbols.

| Symbol | Meaning | Defined in |
| -------------------- | ------------------------------------------------------------ | ---------------- |
| $i$ | a policy | [Section 3](#generator) |
| $R$ | the reference sample: 200 000 policies drawn from the world, on which its constants are set | [Section 3](#generator) |
| $\operatorname{sd}_R$ | the standard deviation over the policies of $R$ | [Section 3](#generator) |
| $\eta$, $\tilde\eta$ | the linear predictor, a weighted sum of the components of the world, and the same divided by its standard deviation on $R$ | [Section 3](#generator) |
| $\beta_0$ | the intercept, which sets the mean frequency | [Section 3](#generator) |
| $s$ | the strength of the signal: the standard deviation of $\log\lambda$ on $R$ | [Section 3](#generator) |
| $\lambda_i$ | the true yearly claim frequency; `lambda_true` in the data | [Section 3](#generator) |
| $e_i$ | the exposure, in years | [Section 3](#generator) |
| $\Theta_i$ | the frailty: a random factor of mean one that no feature shows | [Section 3](#generator) |
| $N_i$ | the number of claims, a Poisson count given $\Theta_i$ | [Section 3](#generator) |
| $\mu_i$ | the true mean severity, the expected amount of one claim; `mu_true` in the data | [Section 3](#generator) |
| $\lambda_i \mu_i$ | the true pure premium per year; `pp_true` in the data | [Section 3](#generator) |
| $\hat\lambda_i$ | a predicted frequency | [Section 4](#score) |
| $h(a, b)$ | half the Poisson deviance of a value $a$ from a prediction $b$ | [Section 4](#score) |
| $\Delta_i$ | the expected excess deviance of the prediction for one policy | [Section 4](#score) |
| $\text{Excess}$ | the sum of $\Delta_i$ over the scored policies, divided by their exposure | [Section 4](#score) |
| $c^*$ | the best constant prediction, which has the Score 0 | [Section 4](#score) |
| $\text{Score}$ | one minus the Excess of the prediction over that of $c^*$ | [Section 4](#score) |
| $C$, $f$, $D$ | a class of models, a member of it, and the dataset on which it is judged | [Section 4](#score) |
| $\text{Ceiling}_D(C)$ | the largest Score that a member of $C$ reaches on $D$ | [Section 4](#score) |
| $p$ | the $p$-value of the Wald test that compares fitted coefficients with the true ones | [Section 5](#levels) |
| $S_\text{ref}$ | the mean Score of the best fitted baseline on a set of tasks, Scores below 0 counted as 0; the tasks are the tuning worlds 0-19 of a level for R-FR1 and the 8 open tasks of a cell for R-FR2 | [Section 6](#family-risk) |
| $K$ | the secret master key of a suite | [Section 7](#suite) |
| $F(\kappa, x_1, \dots, x_k)$ | the HMAC, a keyed hash, of the fields $x_1$ to $x_k$ with the key $\kappa$ | [Section 7](#suite) |
| $T$, $d$ | the key of one hidden task, and the hash of the descriptor of the task | [Section 7](#suite) |
:::

::: {#tbl-names}
Table: Names.

| Name | Meaning | Defined in |
| -------------------- | ------------------------------------------------------------ | ---------------- |
| `dgp_seed`, `seed` | the integers that fix a world and a portfolio | [Section 3](#generator) |
| `L0` to `L4`, `L4T` | the six cells of the suite: a level with a random split, and level 4 with a later test part | [Section 5](#levels) |
| L3.1 to L3.3, L4.1 to L4.3, A1 to A3 | single criteria of the stages v0.3 and v0.4; not names of cells | [Section 5](#levels) |
| `baseline-null` | a constant: for the frequency, the claims of the training part divided by its exposure; class `Null` | [Section 9.1](#open-tasks) |
| `baseline-glm` | generalised linear model (GLM), with one coefficient for a numeric feature and for each category; classes `PoissonGLM` and, for the severity, `GammaGLM` | [Section 9.1](#open-tasks) |
| `baseline-gam` | generalised additive model (GAM), with a smooth curve for each numeric feature; class `PoissonGAM` | [Section 9.1](#open-tasks) |
| `baseline-lightgbm` | boosted trees; classes `LightGBMPoisson` and, for the pure premium, `LightGBMTweedie` | [Section 9.1](#open-tasks) |
| `baseline-glmm` | generalised linear mixed model (GLMM): a GLM that shrinks the effects of vehicle models and postcodes with few claims, as credibility does; class `PoissonGLMM` | [Section 9.1](#open-tasks) |
| `family-prior`, `family-dictionary` | the entries that use the code of the generator: the prior of FR1 and the dictionary model of FR2 | [Section 6](#family-risk) |
| flat | said of a GLM or GAM that fits a free coefficient for every vehicle model and every postcode | [Section 9.1](#open-tasks) |
| oracle | the truth used as a prediction; its Score is 1 | [Section 4](#score) |
| frozen-time oracle | the truth of each policy as it would be at the mean start date of the training part; it knows everything except the drift after that date | [Section 5](#levels) |
| FR1, FR2 | the two statistics of family risk | [Section 6](#family-risk) |
| R-FR1, R-FR2 | the rules that set a limit to them; W3 and W4 are their runs | [Section 6](#family-risk) |
| estimated reach of the code | a ceiling that estimates what a better use of the code could bring; the second line of the specification | [Section 9.3](#wider-family) |
| G2, G4, G5, G7 | checks that a release has to pass, called gates | [Section 9.5](#platforms), [Appendix D](#protocols) |
| v0.1 to v0.4, v1.0 | the stages in which the package was developed; the first published version is 1.0.0 | [Section 5](#levels) |
| D-nnn, § | an entry of the decision log and a section of the specification | the notice at the start |
:::

A value written as "mean ± number" gives the standard deviation over worlds, not a standard error,
unless the text says otherwise.

# Appendix B. The knobs of a world {#knobs -}

A level is a preset of the knobs. A user can change any of them, as in
`make_task(2, overrides={"tail_prob": 0.05})`; the tasks of `suite-2027.1` use the presets without a
change. [Table 18](#tbl-knobs) has the knobs in the order of the package: ten for the portfolio and
the frequency, six for the severity, eight for vehicle models, postcodes and time, and five for the
data defects. The accepted values are what the package lets through; they are no advice.

<!-- table: knobs | producer: PAPER | source: insbench.config.Knobs; insbench.list_levels() -->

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

<!-- end table: knobs -->

Some words of the table need an explanation.

- A weight is *nominal* because the components are correlated: it is no share of the variance
  (specification §5.5). The card gives other shares: what a linear design explains, what an additive
  model adds, what the vehicle models and the postcodes hold, and what only interactions carry
  (specification §5.6 and §12.6). A share can be far from the weight with a similar name. At level 1
  the weight of `lin` is [0.1]{.fixed src="spec:7"}, but a linear design explains
  [0.789]{.measured src="spec:7"} of the variance in the median of 20 tuning worlds, because the
  curves of `nonlin` have a large linear part.
- `lin`, `nonlin` and `inter` are the components of [Section 3](#generator), and `w` and `z` are
  their weights and standardised values.
- `Theta` is the frailty $\Theta_i$. With a positive `rho` a policy that has more claims than its
  features tell also tends to have larger ones.
- The DAG is the graph of the features in [Section 3](#generator); a parent is the feature on which
  another one depends. A *ghost* is the parent value of another, independent policy. It has the
  distribution (the marginal) of the real parent, but it has nothing to do with the policy at hand,
  so the link between the two features is cut (specification §4).
- The `aux_*` columns are the noise features: random numbers without an effect on the claims.
- The Matérn range says how far the similarity of the postcode effects reaches. With a larger value
  postcodes that lie further apart still have a similar risk (specification §12.5).
- An *eligible* cell or column is one in which the defect may occur. Input errors spare the area and
  the noise features (specification §13.4). Values are never missing in the driver age and the
  region (specification §13.6).
- The canonical population is the distribution of the clean features and start dates without drift
  (specification §13.6).
- With `MCAR` a cell is missing completely at random. With `MAR` the probability depends on the
  driver age, the region and the start date, which are never missing. With `MNAR` it depends on a
  true value that goes missing itself, for example the age of the vehicle (specification §13.6).

# Appendix C. The card {#card -}

A task made with `make_task` has a card, `task.card()`, and the file `card.json` lies beside the
data of an open task. It says how the data were made, and it is enough to make them again with the
same version of insbench:

```python
make_task(
    card.level,
    n_policies=card.n_policies,
    dgp_seed=card.dgp_seed,
    seed=card.seed,
    overrides=card.knobs,
)
```

The card holds the truth of the world. A hidden task therefore has none: its folder never contains
the file (specification §14.6.1). The layout of the card has a version number of its own, and a card
of an older layout is refused (specification §14.10.6). [Table 19](#tbl-card) lists its keys.

<!-- table: card | producer: PAPER | source: insbench.Card -->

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

<!-- end table: card -->

The split is not part of the card, because one task can be split in several ways. For a task of the
suite the definition of the suite records it.

# Appendix D. The acceptance protocols {#protocols -}

[Section 5](#levels) lists the criteria of v0.1 to v0.4 and their results. This appendix says how the
runs were made, where the thresholds come from and what did not go as planned.

**The steps of a stage.**

1. The criteria, their thresholds and the range of the acceptance worlds are written down and
   committed (D-023, D-085, D-129).
2. The preset of the level is tuned on the worlds 0-99 with `seed` 0. Since v0.3 the benchmark tools
   refuse the sample `seed` of an acceptance world on any other world (D-090). The tool with which
   levels 0 to 3 were tuned refuses changed knobs on the worlds of v0.4; on those of v0.1 to v0.3 it
   only warns (D-155).
3. The criteria are run on the acceptance worlds. A task has 200 000 policies, of which 40 000 are
   the test part; the check of a mean uses 1 000 000 policies of one world. The `seed` equals the
   `dgp_seed`, so no two worlds share a portfolio, and none shares that of the tuning (D-058).
4. If a criterion fails, the generator or the preset is examined. The threshold stays.
5. A later stage runs the criteria of the earlier stages again.

The history of the repository shows that the thresholds of every stage were committed before the run
that [Table 3](#tbl-acceptance) reports. The time between the two was short, from minutes to a few
hours, and the same project wrote both. For v0.1 this was the second run on the same worlds
([Table 20](#tbl-failures)).

**Where the thresholds come from.** Some rest on a calculation. A band around a target frequency or
severity is four to five standard deviations wide on each side, so a correct generator hardly ever
leaves it (specification §9, D-071). A correct world fails the Wald test with the probability
[0.001]{.fixed src="decisions:D-071"}, if the sample is large enough. The others are choices without
a source, such as the [0.08]{.fixed src="spec:9"} of the ceilings: at level 1 this is about four
times what a fitted additive model loses by estimation (D-057).

**A margin in the tuning.** Several criteria ask only for the right sign of a difference. For two of
them, the loss under drift in v0.3 and the loss by defects in v0.4, the tuning asked for more. In
each of 20 tuning worlds every model had to lose at least four standard deviations of the sampling
noise, measured on 20 other samples of world 0 (D-107, D-140). In v0.4 each task is compared with
its twin, the same task without defects, so the difference is owed to the defects alone
(specification §13.12). For L3.2 the tuning asked for a difference of at least
[0.01]{.fixed src="spec:12.7"} in each of 20 tuning worlds (specification §12.7). For L3.1 and for
the loss of the frozen-time oracle in L4.3 it asked for no margin.

**What did not go as planned.** [Table 20](#tbl-failures) lists the failures and departures that we
found in the decision log and in the pull requests. [Section 5](#levels) tells how the failure of
v0.2 was decided; here is its reason.

::: {#tbl-failures}
Table: Failures and changes on the way to the five levels.

| Stage | What happened | What was done | Source |
| ------ | -------------------------------------------- | -------------------------------------------- | -------------- |
| v0.1 | At first a level was defined by the baseline that should lead there by a margin. In the tuning level 1 missed this margin, and its signal was made weaker until it held. | The criterion was replaced by the class ceilings, because it judged three fitted models and not the level. The change of level 1 was taken back. | D-028, D-053, D-057 |
| v0.1 | The acceptance worlds 1000-1019 had been run once under this first criterion, which held in all 20 worlds. A design review then found faults in the generator, such as an effect of bonus-malus that was not monotone. | Generator and criteria were changed on the same day, and the same worlds were run again, now with `seed` equal to `dgp_seed`. So they were not fresh for the criteria of v0.1, nor for those of v0.2, which were written later. | D-057, D-058, D-250, [pull request 2](https://github.com/sobsobsobsobsob/insbench/pull/2) |
| v0.2 | The severity criterion failed in world 1015. On samples of this size the test rejects [0.33 %]{.measured src="decisions:D-071"} of correct worlds and not one in a thousand, so one of 20 fails with a probability of about [6.5 %]{.measured src="decisions:D-071"}. | The failure stayed on record. The owner chose a larger sample later and added 20 fresh worlds; the threshold did not change. | D-071, D-179 |
| v0.3 | Probes during the design had looked at the worlds 1000-1019. Later a test of v0.2 ran once on world 1000 by mistake; it fits and scores no model. | The criteria of v0.3 got the fresh worlds 2000-2019. | D-090 |
| v0.3 | In the tuning of level 3 one fit took [15.1]{.measured src="decisions:D-098"} seconds, where 15 were allowed. The rule said to lower the number of postcodes. | The rule was not followed: the code of the model was made faster and the preset kept. The data did not change. | D-098 |
| v0.3 | None of the eight strengths of the drift that were listed in advance passed the tuning. | The list was continued to stronger drift, with an end fixed before the next result was seen. The next one passed; the criterion did not change. | D-107, D-125 |
| v0.4 | Seven settings of the defect rates failed in the tuning. | The eighth passed, narrowly: [4.02]{.measured src="decisions:D-140"} standard deviations where 4 were required, with the missing rate at the largest value that the plan allowed. | D-140 |
| v1.0 | The wider family of worlds failed its criteria in both tuning passes. | It was dropped by a rule fixed before the runs ([Section 6](#family-risk)). | D-217 |
:::

**The runs with the released code.** The protocols of v0.1 to v0.4 ran again on GitHub Actions for
the release of 1.0.0, with the severity criterion at its larger sample and also in the fresh worlds
5000-5019. All their criteria held (gates G4 and G7 of `docs/release-records/1.0.0.md`). The rules
of family risk were judged once and not run again; [Section 9.2](#marks) says where they fail.
