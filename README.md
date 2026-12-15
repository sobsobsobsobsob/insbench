# insbench

**Status: pre-alpha.** Version 0.2 ("Severity") is in development: claim
frequency, claim severity and pure premium on difficulty levels 0-2. Geography,
drift and data defects arrive in later versions; see
[the roadmap](docs/PROJECT_OVERVIEW.md).

insbench generates synthetic motor-insurance portfolios in which the true
expected claim frequency and the true expected claim severity of every policy
are known, and scores frequency, severity and pure-premium models against that
truth. It is a task generator, not a fixed dataset: a *world* (the true
frequency and severity as functions of the policy features) is defined by a
difficulty level, a few knobs and a `dgp_seed`, and any number of portfolios can
be drawn from it.

Because the truth is known, a model is scored by how far its predictions are
from the best possible prediction (the *oracle*), not only by its fit to noisy
observed claim counts, and the best Score a whole model class can reach (its
*ceiling*) can be computed. This makes it possible to compare a GLM, a GAM and a
gradient-boosting model on worlds whose structure is known, and to see which
kind of structure each model can and cannot capture.

## Install

insbench is not on PyPI yet, and the repository is private for now. Install it
from a clone (Python 3.11 or newer):

```bash
git clone https://github.com/sobsobsobsobsob/insbench.git
cd insbench
python -m venv .venv && source .venv/bin/activate
pip install -e .                  # the generator and the metrics (numpy, scipy, pandas)
pip install -e ".[baselines]"     # also the baseline models (statsmodels, patsy, lightgbm)
pip install -e ".[parquet]"       # also Parquet output of the command line (pyarrow)
```

On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.

## Quickstart

The code blocks below form one Python session; run them in order. Together they
take under half a minute on a laptop.

Make a task: level 1, 100,000 policies, world `dgp_seed=7`, sample `seed=42`.

```python
from insbench import make_task

task = make_task(level=1, n_policies=100_000, dgp_seed=7, seed=42)
print(task)
```

```text
Task(level=1 'smooth', n_policies=100,000, dgp_seed=7, seed=42)
  data: 10 features, 55,526.5 policy-years, 5,558 claims (observed frequency 0.1001, target_freq 0.1)
  amounts: 11,268,746.22 in total (observed severity 2,027.48, target_sev 2000.0)
```

Look at the data. `task.data` is a `Dataset` with the features `X`, `exposure`
(in years) and `claim_count`; `to_frame()` puts them in one table.

```python
policies = task.data.to_frame()
print(policies.head(3).to_string())
```

```text
   policy_id  driver_age  licence_years  bonus_malus  vehicle_age  vehicle_power vehicle_brand    fuel region     density area  exposure  claim_count
0          1          50             26           50            3             12           B11  petrol    R20  255.672487    C  1.000000            0
1          2          42             22           50            5              8           B03  petrol    R02   18.975557    A  1.000000            0
2          3          70             45           50            1              4           B04  petrol    R02   24.917123    A  0.071233            0
```

Split into a training and a test part (random, 20 % test, determined by `seed`):

```python
train, test = task.split()
print(len(train), len(test))
```

```text
80000 20000
```

Fit a baseline on the training part and evaluate its predictions on the test
part. Models predict annual frequencies; `evaluate` accounts for exposure.

```python
from insbench.baselines import PoissonGAM

gam = PoissonGAM().fit(train)
report = task.evaluate(gam.predict(test), on=test)
print(report)
```

```text
insbench report: 20,000 policies, 11,050.0 policy-years, 1,129 claims
-----------------------------------------------------------------------------
score                          0.9707    1 = oracle, 0 = best constant
excess                         0.002025  expected deviance above the oracle
best_constant_excess           0.069194  excess of the constant 0.101248
observed_deviance              0.498731  mean Poisson deviance of the counts
oracle_observed_deviance       0.496542  the same for lambda_true
gini                           0.3867    ranking by pred_rate
oracle_gini                    0.3940    ranking by lambda_true
gini_ratio                     0.9813    gini / oracle_gini
calibration.overall            1.0022    sum(e * pred) / sum(e * lambda_true)
calibration.max_abs_log_ratio  0.0666    over the deciles below
-----------------------------------------------------------------------------
calibration by exposure-weighted decile of pred_rate (1 = lowest):
decile              1     2     3     4     5     6     7     8     9    10
by_decile       0.936 0.978 0.997 1.012 1.010 1.022 1.024 1.031 0.995 0.997
exposure_share  0.100 0.100 0.100 0.100 0.100 0.100 0.100 0.100 0.100 0.100
```

Compare with the other baselines, the `Oracle` (which predicts the true
frequency, Score 1) and `Null` (the training mean, Score close to 0):

```python
from insbench.baselines import LightGBMPoisson, Null, Oracle, PoissonGLM

for model in [Oracle(task), gam, LightGBMPoisson(), PoissonGLM(), Null()]:
    if model is not gam:
        model.fit(train)
    score = task.evaluate(model.predict(test), on=test).score
    print(f"{type(model).__name__:16} {score:6.3f}")
```

```text
Oracle            1.000
PoissonGAM        0.971
LightGBMPoisson   0.931
PoissonGLM        0.844
Null             -0.000
```

Level 1 has smooth non-linear main effects, among them a U-shaped effect of
driver age. The GLM, which is linear in each numeric feature, cannot follow
their bends: no log-linear model can score above 0.860 on this test part, while
the best additive predictor scores 1 there (see
[Class ceilings](#class-ceilings)). Which model scores best is a result for
this task, not part of the level. `Null` is slightly below 0 because the
training mean differs a little from the best constant of the test part.

Print the card of the task: how it was generated, its knobs and the statistics
achieved. `card.to_json()` gives the complete card, including the full world,
as strict JSON.

```python
card = task.card()
print(card)
```

```text
insbench world card: level 1, 100,000 policies, dgp_seed 7, seed 42
generated with insbench 0.2.0.dev0 and numpy 2.5.3 (card schema version 2)
knobs:
  target_freq = 0.1
  signal_strength = 0.6
  weights = [0.1, 0.9, 0.0]
  ...
calibration achieved:
  n_claims = 5558
  total_exposure = 55526.5
  observed_frequency = 0.100096
  expected_frequency = 0.0998041
  ...
data licence: CC0-1.0
Synthetic data generated by insbench. It reflects the assumptions of the generator, not real insurance risk, and must not be used to set real premiums.
```

The truth itself is available for analysis (never give it to a model): the true
frequency, the true mean amount of a claim and their product, the true pure
premium per year.

```python
print(task.truth(test).head(3))
```

```text
   policy_id  lambda_true      mu_true     pp_true
0         10     0.048470  1323.600181   64.155406
1         28     0.170002  1942.108520  330.162003
2         40     0.062853  1237.291050   77.766868
```

### Severity and pure premium

Every claim has an amount. `claims` holds one row per claim (`policy_id`,
`claim_id`, `amount`); `task.data` and both parts of the split carry their own.

```python
print(train.claims.head(3).to_string())
```

```text
   policy_id  claim_id       amount
0         14         1  1598.311415
1         21         2  3215.553865
2         57         4   362.291659
```

Fit a gamma GLM of the mean amount of a claim and evaluate it on the test part.
`evaluate_severity` weights each policy by its expected number of claims, so a
severity model is scored on every policy of the test part, with or without
claims, and the claim noise does not enter the Score:

```python
from insbench.baselines import GammaGLM

gamma = GammaGLM().fit(train)
print(task.evaluate_severity(gamma.predict(test), on=test))
```

```text
insbench severity: 20,000 policies, 11,050.0 policy-years, 1,129 claims
---------------------------------------------------------------------------
score                          0.8039    1 = oracle, 0 = best constant
excess                         0.039938  expected deviance above the oracle
best_constant_excess           0.203634  excess of the constant 2015.566807
observed_deviance              1.226383  mean gamma deviance per claim
oracle_observed_deviance       1.182858  the same for mu_true
gini                           0.2343    ranking by pred_severity
oracle_gini                    0.2568    ranking by mu_true
gini_ratio                     0.9123    gini / oracle_gini
calibration.overall            1.0268    sum(w * pred) / sum(w * mu_true)
calibration.max_abs_log_ratio  0.1556    over the deciles below
---------------------------------------------------------------------------
calibration by w-weighted decile of pred_severity, w = e * lambda_true:
decile              1     2     3     4     5     6     7     8     9    10
by_decile       0.912 0.979 1.004 1.021 1.043 1.054 1.006 0.969 0.972 1.168
exposure_share  0.100 0.100 0.100 0.100 0.100 0.100 0.100 0.100 0.100 0.100
```

The GLM is log-linear, so at level 1 it misses the bends of the true severity,
as it misses those of the frequency. The pure premium (expected claim amount
per year) is scored with a Tweedie deviance, of power 1.5 by default. The
product of a frequency model and a severity model is a pure-premium model;
`LightGBMTweedie` fits the pure premium directly:

```python
from insbench.baselines import LightGBMTweedie

predictions = {
    "Oracle": Oracle(task, target="pure_premium").fit(train).predict(test),
    "PoissonGAM x GammaGLM": gam.predict(test) * gamma.predict(test),
    "LightGBMTweedie": LightGBMTweedie().fit(train).predict(test),
    "Null": Null(target="pure_premium").fit(train).predict(test),
}
for name, prediction in predictions.items():
    score = task.evaluate_pure_premium(prediction, on=test).score
    print(f"{name:22} {score:6.3f}")
```

```text
Oracle                  1.000
PoissonGAM x GammaGLM   0.961
LightGBMTweedie         0.817
Null                   -0.000
```

`LightGBMTweedie` uses the fixed hyperparameters of `LightGBMPoisson`. With
them it fits noise on small portfolios: below about 100,000 policies its Score
can be far below 0 (see the learning curves in
[benchmarks/README.md](benchmarks/README.md)).

The notebook [notebooks/glm_gam_gbm_levels_0_2.ipynb](notebooks/glm_gam_gbm_levels_0_2.ipynb)
runs the frequency comparison of GLM, GAM and GBM on all three levels, next to
the class ceilings, and shows why the order of the models changes (it was run
with insbench 0.1 and has no severity yet).

## Levels

`insbench.list_levels()` lists the levels, the structure each adds to the true
frequency (column `structure`) and their preset knobs. A level is defined by that
structure and by criteria on the [class ceilings](#class-ceilings) of its
worlds, which the acceptance protocol of [docs/spec.md](docs/spec.md) §9 checks
in each of 20 pre-registered worlds at 200,000 policies. Which baseline scores
best is not part of a level: the benchmarks report it as a result. Levels 3 and
4 are listed but raise `NotImplementedError` until their version.

| Level | Name | What the world contains | Ceiling criteria |
| --- | --- | --- | --- |
| 0 | `glm` | Log-linear world: linear effects of the numeric features and one-hot effects of the categorical ones, so a Poisson GLM is correctly specified and scores close to the oracle. | linear ceiling 1 (≥ 1 − 10⁻⁶) |
| 1 | `smooth` | Smooth non-linearities: monotone and U-shaped effects of the numeric features, part of which a linear predictor cannot follow; no interactions, no steps. | additive ceiling ≥ 0.98 and additive − linear ≥ 0.08 |
| 2 | `interactions` | Interactions: pairwise interactions that no additive model can represent, monotone step functions and ten noise features. | 1 − additive ≥ 0.08 |
| 3 | `geography` | Hundreds of vehicle models and postcodes with spatially correlated risk (insbench 0.3). | set in insbench 0.3 |
| 4 | `real_life` | Level 3 plus a heavy severity tail, drift and data defects (insbench 0.4). | none (robustness is checked) |

The main effect of every numeric feature (its linear and smooth parts together)
has a guaranteed direction at every knob setting: non-decreasing in bonus-malus,
density and vehicle power, non-increasing in vehicle age and licence years, and
U-shaped (non-increasing, then non-decreasing) in driver age. For a feature in
no interaction term (every feature at levels 0 and 1, and at level 2 every
feature outside the selected terms) this is the direction of the true frequency
itself: two policies that differ only in that feature differ by exactly its
main effect in log(lambda). For a feature in a term, the interaction adds a part
that depends on the values of its partners in the term, which can change the
size and even the direction of its effect. At level 1 the U of driver age is
deliberately exaggerated (over worlds, the median relativity to the minimum of
the age curve is about 4.9 at age 20 and 4.8 at age 90), so that the non-linear
part carries a measurable share of the attainable Score; it is a modelling
choice, not a calibration to real portfolios.

Preset knobs of the available levels:

| Knob | Meaning | Level 0 | Level 1 | Level 2 |
| --- | --- | --- | --- | --- |
| `target_freq` | mean true annual frequency (exposure-weighted) | 0.1 | 0.1 | 0.1 |
| `signal_strength` | standard deviation of log(lambda) | 0.6 | 0.6 | 0.6 |
| `weights` | nominal weights of the linear, smooth and interaction components | (1, 0, 0) | (0.1, 0.9, 0) | (0.3, 0.3, 0.4) |
| `n_interactions` | number of interaction terms | 0 | 0 | 3 |
| `interaction_order` | 2 (pairs) or 3 (triples) | 2 | 2 | 2 |
| `step_share` | nominal weight of step functions within the smooth component | 0 | 0 | 0.3 |
| `frailty_var` | variance of the unobserved heterogeneity of claim counts | 0.1 | 0.3 | 0.3 |
| `n_noise_features` | number of `aux_*` columns without effect | 0 | 0 | 10 |
| `dependence_strength` | for each of the five coupled features of the feature DAG, the probability that a policy's value follows its actual parent (independently across features), in [0, 1]; otherwise the parent is an independent draw of its marginal, so the marginals of the DAG features do not depend on it (those of the odd `aux_*` columns do) | 1.0 | 1.0 | 1.0 |
| `full_year_share` | share of policies with a full year of exposure | 0.25 | 0.25 | 0.25 |

The weights are not variance shares: the components are correlated (a monotone
shape is largely linear, and the interaction component is orthogonal only to
additive functions of the features of its own terms), so the shares of the
variance of log(lambda) differ from them. The card stores the shares measured
by least squares on the reference sample of the world
(`card.world["reference"]["shares"]`): `linear`, the part that the GLM's design
holds; `nonlinear`, what the additive class of the
[class ceilings](#class-ceilings) adds to it; `interaction`, the rest, which no
additive model holds. At level 1 the non-linear share is about 0.2, although
its weight is 0.9, because monotone shapes are mostly linear in the transformed
features; at level 2 the three shares are about 0.65, 0.05 and 0.29. The true
frequency of a world depends on neither `dependence_strength` nor
`full_year_share`: they change only the portfolio, and `target_freq` then holds
on the reference sample, not exactly on the portfolio.

Six knobs of the severity have the same defaults at every level. The true
severity of a world is built like the true frequency, from its own random
draws of the same kinds of effects, with the same directions except density,
which lowers the severity. It depends on `dgp_seed`, the severity knobs and the
level's structure knobs (`weights`, `step_share`, `n_interactions`,
`interaction_order`), and through its intercept, calibrated with the expected
claims of the reference sample, on the shape of the true frequency
(`signal_strength`, not `target_freq`). The severity knobs never change the
policies, the true frequency, the claim counts or the split.

| Knob | Meaning | Default |
| --- | --- | --- |
| `target_sev` | mean true severity of a claim on the reference sample (claim-weighted); provisional, no source yet | 2000 |
| `sev_signal_strength` | standard deviation of log(mu) | 0.3 |
| `severity_family` | body of the claim-size distribution, `"gamma"` or `"lognormal"`, both with coefficient of variation 1 | `"gamma"` |
| `tail_prob` | probability of a Pareto tail spliced above the body; 0 switches it off | 0 |
| `tail_alpha` | Pareto index, in (1, 20]; at 2 or below a single claim can carry a large share of a portfolio's total amount | 2.5 |
| `freq_sev_dependence` | rho in [-1, 1], and above -1/(2 `frailty_var`) when `frailty_var` > 0: amounts scale with the claim-count heterogeneity to the power rho | 0 |

Any knob can be overridden; the level supplies the rest. Values are validated
before anything is generated, and knobs of later versions (for example
`inflation`) raise `NotImplementedError`.

```python
task2 = make_task(
    level=2, n_policies=10_000, overrides={"n_noise_features": 50, "frailty_var": 0.0}
)
print(task2)
```

```text
Task(level=2 'interactions', n_policies=10,000, dgp_seed=0, seed=0)
  overrides: frailty_var=0.0, n_noise_features=50
  data: 60 features, 5,535.5 policy-years, 585 claims (observed frequency 0.1057, target_freq 0.1)
  amounts: 1,099,517.35 in total (observed severity 1,879.52, target_sev 2000.0)
```

The ranges, constraints and the generating process behind each knob are in
[docs/spec.md](docs/spec.md).

### Class ceilings

The ceiling of a model class on a dataset is the Score of the best predictor of
the class on that dataset, computed from the truth (spec §8.7).
`task.ceilings(on=dataset)` computes two, both on the features of the truth
only:

- **`linear`**: log-linear models on the 39-column design of `PoissonGLM` (the
  transformed numeric features and one-hot categorical features). It is 1 at
  level 0.
- **`additive`**: any function of each integer feature, a cubic spline with
  20 interior knots (at quantiles of the dataset) of the log density and
  one-hot categorical features, summed on the log scale. It contains the
  linear class, so it is never below the linear ceiling; `1 - additive` is the
  share of the attainable Score that only interactions carry.

A ceiling is an in-sample optimum: the best predictor is chosen on the dataset
itself, from a class whose indicators and knots also come from it; it is not
what a model of the class reaches with unlimited training data. A model of the
class fitted on a training part stays below the ceiling of the test part by its
estimation error, which shrinks as the training part grows, plus its
approximation error against the class, which does not (for `PoissonGAM`, with
its fixed-knot splines, 0.001-0.011 at 200,000 policies). The in-sample optimum
is also optimistic, the more so the smaller the dataset: at level 2 on the
tuning worlds, the additive ceiling exceeds the Score of the additive class's
best model fitted on 200,000 policies by about 0.003 on a test part of 40,000
policies, 0.011-0.014 on 10,000 and 0.05-0.08 on 2,000. Read the ceilings of
small test parts, as in the learning curves, with this in mind. A model outside
both classes, such as LightGBM, can exceed them. For the level-1 task of the
quickstart:

```python
ceilings = task.ceilings(on=test)
print(ceilings)
```

```text
Ceilings(n_policies=20000, linear=0.8602, additive=1.0000, best_constant_excess=0.06919, linear_excess=0.00967, additive_excess=1.876e-08)
```

On the tuning worlds (`dgp_seed` 0-99, 200,000 policies, test part) the median
linear ceiling is 1 at level 0, 0.81 at level 1 and 0.72 at level 2, and the
median additive ceiling is 1 at levels 0 and 1 and 0.78 at level 2, where
`1 - additive` is at least 0.17 in every world. Ceilings are diagnostics, not
part of the card; `ceilings.to_dict()` gives the fields as JSON-ready values.
Ceilings exist for the frequency only; severity and pure-premium ceilings are
not computed (spec §11).

## Reading a Report

All deviances in a frequency `Report` are per policy-year (severity and pure
premium are at the end of this section). `lambda_true` is the true frequency,
`pred_rate` the prediction, `e` the exposure. The definitions are in
[docs/spec.md](docs/spec.md), section 8 (§10.7 for severity and pure
premium).

- **`excess`**: the expected Poisson deviance of the prediction minus that of
  the true frequency, computed from `lambda_true` rather than from the observed
  counts, so it contains no claim noise. It is 0 only for the oracle and
  positive for every other prediction.
- **`score`**: `1 - excess / best_constant_excess`. 1 is the oracle, 0 the best
  constant prediction, a negative value is worse than the best constant. It is
  undefined (NaN) only if all true frequencies are equal. On comparing Scores,
  see [below](#score-comparability-and-noise).
- **`best_constant`** and **`best_constant_excess`**: the constant with the
  smallest excess, which is the exposure-weighted true mean frequency of the
  evaluated policies, and its excess: the yardstick of `score`.
- **`observed_deviance`** and **`oracle_observed_deviance`**: the mean Poisson
  deviance of the observed claim counts under the prediction and under the true
  frequency. They are what one can compute on real data; their difference is
  `excess` in expectation, but noisy.
- **`gini`**, **`oracle_gini`**, **`gini_ratio`**: the Gini coefficient of the
  ranking by the prediction and by the true frequency, from a concentration
  curve with exposure on the horizontal axis; `gini_ratio` is their ratio, at
  most 1. It measures ranking only and ignores the level of the prediction.
- **`calibration`**: predicted over true expected claims,
  `sum(e * pred_rate) / sum(e * lambda_true)`, overall and within ten
  exposure-weighted deciles of the prediction, with the largest absolute log
  ratio over the deciles.

`report.to_dict()` returns all fields as JSON-ready values.

`task.evaluate_severity(pred_severity, on=)` and
`task.evaluate_pure_premium(pred_premium, on=, power=1.5)` return a `Report`
with the same fields; `report.target` and `report.power` say which target and
deviance it holds. The severity is scored with the gamma deviance against
`mu_true`, each policy weighted by its expected number of claims
`e * lambda_true`: the deviances are per expected claim, the best constant is
the claim-weighted mean of `mu_true`, and the Gini and the calibration deciles
use expected claims in place of exposure (the `exposure_share` row then holds
shares of `e * lambda_true`); `observed_deviance` is the mean gamma deviance per
observed claim. The pure
premium is scored with the Tweedie deviance of power `power` (in (1, 2))
against `pp_true`, each policy weighted by its exposure. Scores of different
targets measure different things and are not comparable with each other.

### Score comparability and noise

A Score depends on the world, the knobs and the number of policies. Scores are
comparable across models on the same task (the same test part), not across
levels, knob settings or sample sizes; what a level allows a model class to
reach is given by the [class ceilings](#class-ceilings) (for the frequency) of
the same test part.

A Score also varies with the training sample: between training draws at
200,000 policies the Score of a model has a standard deviation of about 0.01,
so a difference of about 0.02 between two models on one seed is noise. Compare
models over several worlds and seeds: `benchmarks/score_table.py` gives the
ceilings and the Scores of the baselines by level and world, and
`benchmarks/learning_curves.py` the Scores against the number of policies (see
[benchmarks/README.md](benchmarks/README.md)).

## Command line

`insbench generate` writes a task to a directory: `policies`, `claims` and
`truth` as CSV (or Parquet with `--format parquet`, which needs the `parquet`
extra) and the card as `card.json`. `python -m insbench` is the same program.

```bash
insbench generate --out data --level 2 --n-policies 200000 --dgp-seed 7 --seed 42 \
    --set tail_prob=0.05 severity_family=lognormal
insbench levels        # the levels and their preset knobs
insbench --help
```

The defaults are level 0, 100,000 policies and both seeds 0. `--set KEY=VALUE`
overrides a knob; the value is read as JSON when it can be
(`--set 'weights=[0.5,0.5,0]'`) and as a string otherwise. Existing files are
not replaced without `--overwrite`, and a run that fails leaves the directory as
it was. Invalid arguments or knobs exit with status 2; an output that cannot be
written (existing files without `--overwrite`, a write error), `--format
parquet` without pyarrow or a lack of memory exit with status 1, each with a
one-line message (130 after Ctrl-C).

CSV floats are written as the shortest text that reads back exactly with a
correctly rounding reader, such as Python's `float` or `pandas.read_csv` from
pandas 3.1 on. Before pandas 3.1, pass `float_precision="round_trip"`: the old
default parser is faster but can be off by about 1e-12 relative.

## Reproducibility

`dgp_seed` chooses the world: the coefficients, shapes and interactions of the
true frequency and of the true severity. `seed` chooses the sample drawn from
it: features, exposure, claim counts, claim amounts and the split. The same insbench version with the same level,
overrides, `n_policies`, `dgp_seed` and `seed` produces the same data on every
supported operating system and numpy version; golden tests in CI check this.
The first `n` policies do not change when `n_policies` grows (the split does).

The card records the versions (insbench, numpy and its own schema version),
knobs and seeds, so
`make_task(card.level, n_policies=card.n_policies, dgp_seed=card.dgp_seed, seed=card.seed, overrides=card.knobs)`
rebuilds the task with the same insbench version. Before 1.0, a release that
changes the generated data for the same inputs lists the change under "Data
changes" in [CHANGELOG.md](CHANGELOG.md).

## Licences and disclaimer

- Source code: [MIT](LICENSE).
- Generated data (policy and truth tables, world cards): public domain under
  [CC0 1.0](DATA_LICENSE).

Synthetic data from insbench reflects the assumptions of the generator, not
real insurance risk. **Do not use it to set real premiums.**

## Further reading

- [docs/spec.md](docs/spec.md): the data generating process and the metrics.
- [docs/decisions.md](docs/decisions.md): design decisions with alternatives
  and reasons.
- [notebooks/glm_gam_gbm_levels_0_2.ipynb](notebooks/glm_gam_gbm_levels_0_2.ipynb):
  GLM, GAM and GBM on levels 0-2.
- [benchmarks/README.md](benchmarks/README.md): generation time and memory,
  ceilings and Scores by level, world and target (`score_table.py`), learning
  curves of the baselines (`learning_curves.py`), and the realism report of
  generated portfolios (`realism.py`).
- [docs/calibration.md](docs/calibration.md): calibration targets, their
  sources, and the statistics the generator achieves.
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup, checks and workflow.
