# insbench

**Status: stable since version 1.0.0 ("Frozen benchmark").** insbench covers claim
frequency, claim severity and pure premium on difficulty levels 0-4, with
hundreds of vehicle models, postcodes with spatially correlated risk, start and
claim dates, drift and claims inflation, and data defects (missing values, input
errors, duplicate records and exposure artefacts) in the data that models see,
while the truth and the evaluation stay clean. The data of these levels are
frozen for major version 1
([Stability](https://sobsobsobsobsob.github.io/insbench/stability/)).

The suite `suite-2027.1` is a frozen set of 48 open and 72 hidden tasks. The open
tasks can be used from the package, and the provisional command
`insbench suite fetch` downloads the files of all tasks
([Suite](https://sobsobsobsobsob.github.io/insbench/suite/)).
The leaderboard of this suite opens after the release of 1.0.0; until then a
practice round scores the suite `suite-practice`. The page
[How to submit](https://sobsobsobsobsob.github.io/insbench/leaderboard/submit/)
says which suite is scored now. Read the
[scope and known limitations](https://sobsobsobsobsob.github.io/insbench/limitations/) first.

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

insbench needs Python 3.11 or newer:

```bash
pip install insbench                  # the generator and the metrics (numpy, scipy, pandas)
pip install "insbench[baselines]"     # also the baseline models (statsmodels, patsy, lightgbm)
pip install "insbench[parquet]"       # also Parquet output of the command line (pyarrow)
```

On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.

To work on insbench itself, install it from a clone of the repository
([CONTRIBUTING.md](https://github.com/sobsobsobsobsob/insbench/blob/main/CONTRIBUTING.md)):

```bash
git clone https://github.com/sobsobsobsobsob/insbench.git
cd insbench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,baselines,parquet]"
```

## Quickstart

The code blocks below form one Python session; run them in order. Together they
take about a minute on a laptop.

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
(in years), `claim_count` and the `start_date` of each policy; `to_frame()`
puts them in one table. Dates are never columns of `X` (see
[Dates, drift and the out-of-time split](#dates-drift-and-the-out-of-time-split)).

```python
policies = task.data.to_frame()
print(policies.head(3).to_string())
```

```text
   policy_id  driver_age  licence_years  bonus_malus  vehicle_age  vehicle_power vehicle_brand    fuel region     density area  exposure  claim_count start_date
0          1          50             26           50            3             12           B11  petrol    R20  255.672487    C  1.000000            0 2025-09-04
1          2          42             22           50            5              8           B03  petrol    R02   18.975557    A  1.000000            0 2024-05-31
2          3          70             45           50            1              4           B04  petrol    R02   24.917123    A  0.071233            0 2024-09-10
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
generated with insbench ... and numpy ... (card schema version 4)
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

Every claim has an amount and a date. `claims` holds one row per claim
(`policy_id`, `claim_id`, `amount`, `claim_date`, the date within the
policy's period); `task.data` and both parts of the split carry their own.

```python
print(train.claims.head(3).to_string())
```

```text
   policy_id  claim_id       amount claim_date
0         14         1  1598.311415 2022-09-03
1         21         2  3215.553865 2022-10-16
2         57         4   362.291659 2023-09-07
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
[benchmarks/README.md](https://github.com/sobsobsobsobsob/insbench/blob/main/benchmarks/README.md)).

The notebook
[notebooks/glm_gam_gbm_levels_0_2.ipynb](https://github.com/sobsobsobsobsob/insbench/blob/main/notebooks/glm_gam_gbm_levels_0_2.ipynb)
runs the frequency comparison of GLM, GAM and GBM on levels 0-2, next to the
class ceilings, and shows why the order of the models changes.

### Vehicle models and postcodes (level 3)

Level 3 adds two high-cardinality ("hc") columns to `X`, before the noise
features: `vehicle_model`, 400 models nested in the 12 brands, and `postcode`,
2,000 postcodes nested in the 20 regions. Both are pandas categoricals. Each has
an effect on the true frequency within its brand or region, and the postcode
effect is a spatially correlated random field, so neighbouring postcodes have
similar risk. Most models and postcodes have few policies: at 200,000 policies
a postcode has about 4.5 expected training claims.

```python
task3 = make_task(level=3, n_policies=200_000, dgp_seed=7, seed=42)
train3, test3 = task3.split()
print(train3.X[["vehicle_brand", "vehicle_model", "region", "postcode"]].head(3).to_string())
```

```text
  vehicle_brand vehicle_model region postcode
0           B11       B11-011    R20   P01971
1           B03       B03-019    R02   P00592
2           B04       B04-023    R02   P00581
```

The postcodes are the cells of a grid over a disc-shaped country.
`postcode_table(n_postcodes)` gives every label its region and the coordinates
of its cell, in units of the square root of the country's area; two postcodes
are neighbours when they share an edge (`|col - col'| + |row - row'| == 1`).
The coordinates are not columns of `X`: the geometry depends only on
`n_postcodes`, so a model rebuilds it from the number of categories.

```python
from insbench import postcode_table

print(postcode_table(2000).head(3).to_string())
```

```text
  postcode region         x         y  col  row
0   P00001    R01 -0.245967  0.268328  -11   12
1   P00002    R01 -0.223607  0.268328  -10   12
2   P00003    R01 -0.245967  0.290689  -11   13
```

The card holds the share of the variance of log(lambda) that each component
carries on the reference sample of the world; at level 3 the vehicle models
and the postcodes carry about 0.09 each (see [Levels](#levels)):

```python
shares = task3.card().world["reference"]["shares"]
print({name: round(share, 3) for name, share in shares.items()})
```

```text
{'linear': 0.561, 'nonlinear': 0.04, 'vehicle_model': 0.086, 'postcode': 0.084, 'interaction': 0.229}
```

The flat `PoissonGLM` one-hot encodes both columns: one free coefficient per
model and postcode, which it estimates from a handful of claims each. It warns
about the levels without training claims, which it predicts at the rate of a
reference level of their brand or region. `PoissonGLMM` gives the models and
the postcodes random effects instead, shrunk towards the brand and the region
(and, for the postcodes, towards their neighbours), with the variances chosen
by empirical Bayes. Its fixed part is the `PoissonGLM` of levels 0-2, which is
what `PoissonGLM` fits when the two columns are left out of `X`:

```python
import dataclasses
import warnings

from insbench.baselines import PoissonGLMM


def without_hc(part):
    return dataclasses.replace(part, X=part.X.drop(columns=["vehicle_model", "postcode"]))


glmm = PoissonGLMM().fit(train3)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # levels without training claims
    flat = PoissonGLM().fit(train3)
predictions = {
    "Oracle": Oracle(task3).fit(train3).predict(test3),
    "PoissonGLMM": glmm.predict(test3),
    "PoissonGLM without hc": PoissonGLM().fit(without_hc(train3)).predict(without_hc(test3)),
    "PoissonGLM (flat)": flat.predict(test3),
}
for name, prediction in predictions.items():
    score = task3.evaluate(prediction, on=test3).score
    print(f"{name:22} {score:6.3f}")
```

```text
Oracle                  1.000
PoissonGLMM             0.669
PoissonGLM without hc   0.600
PoissonGLM (flat)       0.157
```

The gap between `PoissonGLMM` and the GLM without the hc columns is what the
two effects are worth to a model that can learn them; the flat GLM loses more
to noise than it gains. `PoissonGLMM(spatial=False)` gives the postcodes
independent effects, like the models. The fitted model holds its
`random_effects` (one `pandas.Series` per column, over all labels) and its
`variance_components`: the sd of the vehicle-model effects, and the precision
`tau` and the spatial weight `rho` (between 0 and 1) of the postcode prior:

```python
print({name: round(value, 3) for name, value in glmm.variance_components.items()})
```

```text
{'sigma_vehicle_model': 0.181, 'tau_postcode': 15.85, 'rho_postcode': 0.937}
```

The LightGBM baselines take the two columns as integer codes in category
order (brand by brand and region by region). `GammaGLM` ignores them, although
at level 3 the true severity has vehicle-model and postcode effects of its
own; no severity baseline models them yet. A knob `n_vehicle_models` or
`n_postcodes` above 0 with its weight at 0 adds the column without an effect,
like a noise feature (see [Levels](#levels) for the knobs).

### Dates, drift and the out-of-time split

Every policy starts on a day from 2021-01-01 to 2025-12-31
(`Dataset.start_date`), and every claim falls on a day within its policy's
period (`claim_date`). Dates are never columns of `X`, and no baseline uses
them; a model of your own can read `data.start_date`. `split("out_of_time")`
puts the policies that start last into the test part (20 % by default), so
every training policy starts on or before every test policy:

```python
train_t, test_t = task.split("out_of_time")
print(train_t.start_date.max(), test_t.start_date.min())
```

```text
2024-12-31 2024-12-31
```

Three knobs, all 0 by default and at most 1, make the portfolio and the truth
move in calendar time:

- `covariate_drift`: the mix of the portfolio changes with the start date
  (older drivers and vehicles, denser areas, fewer diesel and more hybrid
  cars); the truth stays the same function of the features.
- `concept_drift`: the true frequency moves, over the six years from
  2021-01-01, from the world of `dgp_seed` towards a second world drawn with it,
  with a level trend of -0.12 per year in log(lambda) at `concept_drift` 1
  (`insbench.timeline.LEVEL_TREND`, a stress setting tuned for the drift
  criterion of v0.3, not a calibrated trend).
- `inflation`: annual claims inflation r; amounts grow with the price index
  (1 + r)^t, which is 1 on 2021-01-01.

Under concept drift or inflation the truth of a policy is an average over its
own period: `lambda_true` is its expected annual frequency given its features,
start date and exposure, and `mu_true` the expected amount of its claims, so
`Oracle` still scores 1 on both splits. Without drift the start dates are
independent of everything else and the out-of-time split is a placebo, which
scores like the random split up to noise; with drift a time-unaware model
extrapolates its training period and scores lower out of time:

```python
drifting = make_task(
    level=1,
    n_policies=100_000,
    dgp_seed=7,
    seed=42,
    overrides={"covariate_drift": 1.0, "concept_drift": 1.0},
)
for name, example in [("no drift", task), ("drift", drifting)]:
    for kind in ["random", "out_of_time"]:
        train_k, test_k = example.split(kind)
        prediction = PoissonGAM().fit(train_k).predict(test_k)
        print(f"{name:8} {kind:11} {example.evaluate(prediction, on=test_k).score:6.3f}")
```

```text
no drift random       0.971
no drift out_of_time  0.968
drift    random       0.901
drift    out_of_time  0.683
```

With inflation the mean amount of a claim grows with its date. The card's
`calibration["achieved"]["by_start_year"]` gives, for each start year, the
observed and the expected frequency and severity (here the mean amount of a
claim), which show the trends of a drifting task; a severity model fitted on
the earlier policies falls behind:

```python
inflated = make_task(level=1, n_policies=100_000, dgp_seed=7, seed=42, overrides={"inflation": 0.1})
print("start year  observed  expected")
for row in inflated.card().calibration["achieved"]["by_start_year"]:
    print(f"{row['year']:10}  {row['observed_severity']:8.1f}  {row['expected_severity']:8.1f}")
for kind in ["random", "out_of_time"]:
    train_k, test_k = inflated.split(kind)
    prediction = GammaGLM().fit(train_k).predict(test_k)
    print(f"{kind:11} {inflated.evaluate_severity(prediction, on=test_k).score:6.3f}")
```

```text
start year  observed  expected
      2021    2139.2    2195.6
      2022    2477.9    2370.3
      2023    2620.9    2622.7
      2024    3037.2    2874.8
      2025    3202.5    3184.3
random       0.737
out_of_time  0.506
```

`benchmarks/drift_table.py` compares the two splits for every baseline over
many worlds (see
[benchmarks/README.md](https://github.com/sobsobsobsobsob/insbench/blob/main/benchmarks/README.md)).

### Data defects and the clean truth

Real portfolios have gaps and mistakes. Four rates, all 0 by default and at
levels 0-3, put such defects into the data that a model sees, and a fifth
knob says how missingness depends on the policy:

- `missing_rate` p, in [0, 0.5] per eligible cell, and `missing_mechanism`,
  `"MCAR"` (the default), `"MAR"` or `"MNAR"`: missing values. They come by
  source block, and the columns of a block present in `X` are missing
  together: `licence` (`licence_years`), `history` (`bonus_malus`), `vehicle`
  (`vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `vehicle_model`),
  `location` (`density`, `area`, `postcode`) and `auxiliary` (every `aux_*`
  column). `driver_age` and `region` are never missing. Without covariate
  drift every eligible column is missing with probability p on average over
  the policies. Under MCAR the probability is the same for every policy;
  under MAR it depends on the clean driver age, region and start date; under
  MNAR on the block's own clean value (short licences, a malus, new vehicles
  and rural areas go missing more often; the `auxiliary` block stays MCAR).
- `error_rate` ρ, in [0, 1] per eligible cell: input errors of a validated
  entry system. Each cell of `driver_age`, `licence_years`, `bonus_malus`,
  `vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `region`,
  `density`, `vehicle_model` and `postcode` (the last two when present) is
  selected with probability ρ and gets one of its column's forms: a
  mistyped last digit, kept in the column's range; a default (`bonus_malus`
  100, `vehicle_age` 0); the sentinel 99 (`driver_age`, `vehicle_age`);
  `density` divided by 100 (a wrong unit); or an adjacent level of a
  categorical. Labels stay in their category list. `area` and the `aux_*`
  columns are never changed, so a wrong `density` leaves `area` inconsistent
  with it, a detectable cue.
- `duplicate_rate` δ, in [0, 1] per policy: a policy has one copy record
  with probability δ, its observed record without the claims
  (`claim_count` 0, no claim rows), with the id 10^9 + `policy_id`
  (`insbench.config.COPY_ID_OFFSET`), right after the original record.
- `exposure_error_rate` ε, in [0, 1] per policy: the recorded exposure is an
  artefact with probability ε, `full_term` (365 days recorded) or `overlap`
  (1 to 83 days of an adjacent term added). Artefacts only enlarge the
  exposure, so the recorded exposure lies in (0, 448/365] and every claim
  date stays inside the recorded period.

Defects are an observation layer: `make_task` builds the clean task exactly
as without defects and then derives the observed records from the clean
features, day counts and start dates, with random numbers drawn from `seed`
alone. The truth, the claim counts, the claims and the evaluation stay
clean. A task with a positive rate prints one more line, the `defects:` of
its records; the `data:` line keeps describing the clean portfolio:

```python
defects = {
    "missing_rate": 0.1,
    "missing_mechanism": "MNAR",
    "error_rate": 0.05,
    "duplicate_rate": 0.02,
    "exposure_error_rate": 0.05,
}
dirty = make_task(level=2, n_policies=100_000, dgp_seed=7, seed=42, overrides=defects)
print(dirty)
```

```text
Task(level=2 'interactions', n_policies=100,000, dgp_seed=7, seed=42)
  overrides: missing_rate=0.1, missing_mechanism='MNAR', error_rate=0.05, duplicate_rate=0.02, exposure_error_rate=0.05
  data: 20 features, 55,526.5 policy-years, 5,446 claims (observed frequency 0.0981, target_freq 0.1)
  defects: 101,969 records (1,969 copies), 178,300 missing cells, 41,023 wrong cells, 4,393 exposure artefacts
  amounts: 10,889,049.64 in total (observed severity 1,999.46, target_sev 2000.0)
```

`task.data` and both parts of the split hold the observed records:

```python
records = dirty.data.to_frame()
columns = ["policy_id", "licence_years", "bonus_malus", "density", "area", "exposure"]
print(records.loc[[1, 3, 52, 53, 55], columns].to_string())
```

```text
     policy_id  licence_years  bonus_malus      density area  exposure
1            2           22.0         55.0          NaN  NaN  1.000000
3            4            NaN         50.0  5691.146402    E  0.556164
52          53           32.0         50.0   189.417839    B  1.000000
53  1000000053           32.0         50.0   189.417839    B  1.000000
55          55           41.0         62.0    20.427732    E  0.057534
```

Policy 2 lost its `location` block and has a mistyped bonus-malus (its
clean value is 50), policy 4 lost its licence years, policy 53 has a
`full_term` artefact (its clean exposure is 0.077) and a copy right after
it, and the density of policy 55 is in the wrong unit (2,042.8 in the clean
data). When `missing_rate` is above 0, the four integer columns that can be
missing (`licence_years`, `bonus_malus`, `vehicle_age`, `vehicle_power`) are
float64 with NaN; categoricals keep their dtype, and `driver_age` stays
int64. Claim counts, claims, claim dates and start dates are never
defective.

`task.n_policies` counts distinct policies and `len(task.data)` the
records; `make_task` refuses `n_policies` of 10^9 or more when
`duplicate_rate` is above 0. The split is decided on policies with the same
random numbers as without defects: the training part holds every record of
its policies, each copy right after its original, and the test part only the
original record of each test policy. `task.clean_data(on)` returns the clean
data of the distinct policies of a dataset, which are the data of the *twin*,
the same task with every rate at 0:

```python
twin = make_task(level=2, n_policies=100_000, dgp_seed=7, seed=42)
print(dirty.n_policies, len(dirty.data), dirty.clean_data(dirty.data) == twin.data)
train_d, test_d = dirty.split()
train_c, test_c = twin.split()
print(len(train_d), len(test_d), (test_d.policy_id == test_c.policy_id).all())
```

```text
100000 101969 True
81579 20000 True
```

The evaluation reads the clean exposure, claim counts and truth of each
row's policy, never the recorded values, so `Oracle` still scores 1 on the
observed parts and `evaluate(pred, on=test)` equals `evaluate(pred,
on=task.clean_data(test))`; the same holds for `evaluate_severity`,
`evaluate_pure_premium`, `truth` and `ceilings`. On a task with defects a
dataset is checked against the task by `policy_id`, `claim_count` and
`start_date`, not by its exposure, so a cleaned exposure of your own is
accepted.

The baselines handle the defects internally, without warnings. A value of
a numeric feature outside its range (a sentinel 99, a density divided below
1) counts as missing. The regressions impute a missing value with the lower
median of the valid training values or, for `vehicle_brand`, `fuel` and
`region`, their exposure-weighted mode, and add a 0/1 column
`missing[<column>]` for each block with missing training values (kept when
those rows hold a claim); in `PoissonGLM`, `PoissonGAM` and `PoissonGLMM` a
missing vehicle model or postcode takes the effect of its brand or region.
LightGBM reads missing values natively. Every baseline caps the recorded
exposure at 1, and an unknown label still raises `ValueError`. Duplicate
records are not detected: they are ordinary training rows. The rules act
only on defective cells, so they change nothing on data without defects. Comparing each model fitted on the
twin with the same model fitted on the observed data shows what the defects
cost:

```python
oracle = Oracle(dirty).fit(train_d).predict(test_d)
print(dirty.evaluate(oracle, on=test_d).score)
for model in [PoissonGLM, PoissonGAM, LightGBMPoisson]:
    clean = twin.evaluate(model().fit(train_c).predict(test_c), on=test_c).score
    observed = dirty.evaluate(model().fit(train_d).predict(test_d), on=test_d).score
    print(f"{model.__name__:16} {clean:6.3f} {observed:6.3f}")
```

```text
1.0
PoissonGLM        0.686  0.583
PoissonGAM        0.683  0.630
LightGBMPoisson   0.861  0.778
```

Here the three models lose about 0.05 to 0.10 of their Score; how much a
model loses depends on the task and is a result, not part of a level. The
loss has two sides: the model learns from defective training records, and it
predicts from defective test features. `benchmarks/score_table.py` at level 4
separates them by also scoring the fit on the observed training part on
`task.clean_data(test)` (see
[benchmarks/README.md](https://github.com/sobsobsobsobsob/insbench/blob/main/benchmarks/README.md)).

The card describes the defects in `card.corruption` (the rates, columns,
forms, blocks, streams and, under `missing["dtypes"]`, the dtypes to pass to
`pandas.read_csv`) and counts them in
`card.calibration["achieved"]["observed"]`; every other statistic of
`achieved` stays one of the clean portfolio. Both are `None` without
defects. `recorded_frequency`, the claims over the recorded exposure of all
records, is what a naive analysis of the observed data finds:

```python
achieved = dirty.card().calibration["achieved"]
recorded = achieved["observed"]["recorded_frequency"]
print(round(achieved["observed_frequency"], 4), round(recorded, 4))
```

```text
0.0981 0.0938
```

Each defect has its own random numbers and every flag compares a uniform with
its rate, so the defects at a smaller rate are a subset of those at a larger
one, with the same values (for missing values, under the same mechanism), and
the first m policies of a task keep their records when `n_policies` grows.
`coefficient_recovery` refuses a task with any defect: the observed design is
not the design of the true coefficients. Level 4 switches every defect on (see
[Levels](#levels)).

## Levels

`insbench.list_levels()` lists the levels, the structure each adds to the true
frequency (column `structure`) and their preset knobs. A level is defined by that
structure and by acceptance criteria that the protocol of the
[specification](https://sobsobsobsobsob.github.io/insbench/spec/)
checks in each of 20 pre-registered worlds at 200,000 policies. At levels 0-2 the criteria are on the
[class ceilings](#class-ceilings) of the worlds (spec §9, worlds `dgp_seed`
1000-1019). Level 3 is certified by the share of its vehicle-model and postcode
effects and by the comparison that the roadmap asks for, a model that accounts
for the hierarchy against GLMs that do not (spec §12.12, worlds `dgp_seed`
2000-2019); the ceilings do not separate these effects. Level 4 certifies no
single structure but robustness: every structure of levels 1-3 and of the
time axis is present at once, every baseline fits and predicts on the
observed data, and the defects cost the models that read `X` (spec §13.12,
worlds `dgp_seed` 3000-3019). Beyond these comparisons, which baseline
scores best is not part of a level: the benchmarks report it as a result.

| Level | Name | What the world contains | Acceptance criteria |
| --- | --- | --- | --- |
| 0 | `glm` | Log-linear world: linear effects of the numeric features and one-hot effects of the categorical ones, so a Poisson GLM is correctly specified and scores close to the oracle. | linear ceiling 1 (≥ 1 − 10⁻⁶) |
| 1 | `smooth` | Smooth non-linearities: monotone and U-shaped effects of the numeric features, part of which a linear predictor cannot follow; no interactions, no steps. | additive ceiling ≥ 0.98 and additive − linear ≥ 0.08 |
| 2 | `interactions` | Interactions: pairwise interactions that no additive model can represent, monotone step functions and ten noise features. | 1 − additive ≥ 0.08 |
| 3 | `geography` | Level 2 plus vehicle models nested in brands and postcodes nested in regions, with effects within the brand and within the region; the postcode effect is spatially correlated. | share of the vehicle-model and postcode effects ≥ 0.08; `PoissonGLMM` scores higher than the flat `PoissonGLM`, and than `PoissonGLM` without these two columns, in ≥ 18 of 20 worlds |
| 4 | `real_life` | As in real life: level 3 plus a heavy severity tail, moderate drift and data defects (missing values, input errors, duplicates, exposure artefacts); the observed data carry the defects while the truth and the evaluation stay clean. | every baseline fits and predicts on the observed data of both splits; `LightGBMPoisson`, `PoissonGLMM`, `PoissonGLM` and `PoissonGAM` without the vehicle-model and postcode columns, `GammaGLM` (severity) and `LightGBMTweedie` (pure premium) score lower on the observed than on the clean data in ≥ 18 of 20 worlds; in every world the vehicle-model and postcode shares sum to ≥ 0.08, 1 − additive ≥ 0.08, the frozen-time oracle scores lower out of time, and the severity tail is on |

The main effect of every numeric feature (its linear and smooth parts together)
has a guaranteed direction at every knob setting: non-decreasing in bonus-malus,
density and vehicle power, non-increasing in vehicle age and licence years, and
U-shaped (non-increasing, then non-decreasing) in driver age. For a feature in
no interaction term (every feature at levels 0 and 1, and at levels 2 and 3
every feature outside the selected terms) this is the direction of the true
frequency itself: two policies that differ only in that feature differ by
exactly its main effect in log(lambda), also under concept drift at every
date. For a feature in a term, the interaction adds a part
that depends on the values of its partners in the term, which can change the
size and even the direction of its effect. No interaction term involves a
vehicle model or a postcode. At level 1 the U of driver age is
deliberately exaggerated (over worlds, the median relativity to the minimum of
the age curve is about 4.9 at age 20 and 4.8 at age 90), so that the non-linear
part carries a measurable share of the attainable Score; it is a modelling
choice, not a calibration to real portfolios.

Preset knobs of the available levels:

| Knob | Meaning | Level 0 | Level 1 | Level 2 | Level 3 | Level 4 |
| --- | --- | --- | --- | --- | --- | --- |
| `target_freq` | mean true annual frequency (exposure-weighted) | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| `signal_strength` | standard deviation of log(lambda) | 0.6 | 0.6 | 0.6 | 0.6 | 0.6 |
| `weights` | nominal weights of the linear, smooth and interaction components (sum 1) | (1, 0, 0) | (0.1, 0.9, 0) | (0.3, 0.3, 0.4) | (0.3, 0.3, 0.4) | (0.3, 0.3, 0.4) |
| `n_interactions` | number of interaction terms | 0 | 0 | 3 | 3 | 3 |
| `interaction_order` | 2 (pairs) or 3 (triples) | 2 | 2 | 2 | 2 | 2 |
| `step_share` | nominal weight of step functions within the smooth component | 0 | 0 | 0.3 | 0.3 | 0.3 |
| `frailty_var` | variance of the unobserved heterogeneity of claim counts | 0.1 | 0.3 | 0.3 | 0.3 | 0.3 |
| `n_noise_features` | number of `aux_*` columns without effect | 0 | 0 | 10 | 10 | 10 |
| `dependence_strength` | for each coupled feature of the feature DAG (five, and the postcode as a sixth when there is one), the probability that a policy's value follows its actual parent (independently across features), in [0, 1]; otherwise the parent is an independent draw of its marginal, so the marginals of the DAG features do not depend on it (those of the odd `aux_*` columns do) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `full_year_share` | share of policies with a full year of exposure | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| `n_vehicle_models` | number of vehicle models over the 12 brands: 0 (no `vehicle_model` column) or 24-2000 | 0 | 0 | 0 | 400 | 400 |
| `vehicle_model_weight` | nominal weight of the vehicle-model effect, in [0, 4]; above 0 it needs `n_vehicle_models` > 0 | 0 | 0 | 0 | 0.15 | 0.15 |
| `n_postcodes` | number of postcodes: 0 (no `postcode` column) or 200-5000 | 0 | 0 | 0 | 2000 | 2000 |
| `spatial_range` | range of the spatial field of the postcode effect (Matérn 3/2), in [0.02, 0.5] units of the square root of the country's area; used only when `postcode_weight` > 0 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| `postcode_weight` | nominal weight of the postcode effect, in [0, 4]; above 0 it needs `n_postcodes` > 0 | 0 | 0 | 0 | 0.15 | 0.15 |

The level-3 values of the five knobs of vehicle models and postcodes are
constants without a source, frozen for insbench 1.x (D-177) and kept by the
tuning rule of spec §12.7 on the tuning worlds (its runtime step was met by a faster engine
instead of fewer postcodes, D-098). The two hc weights are on the scale of
`weights` but outside its sum, so the five nominal weights of level 3 sum to
1.3. A count above 0 with its weight at 0 adds the column to `X` without an
effect: the truth and the reference sample do not change.

The weights are not variance shares: the components are correlated (a monotone
shape is largely linear, and the interaction component is orthogonal only to
additive functions of the features of its own terms), so the shares of the
variance of log(lambda) differ from them. The card stores the shares measured
by least squares on the reference sample of the world
(`card.world["reference"]["shares"]`): `linear`, the part that the GLM's design
holds; `nonlinear`, what the additive class of the
[class ceilings](#class-ceilings) adds to it; `vehicle_model` and `postcode`,
what the vehicle-model effect and then the postcode effect add to that;
`interaction`, the rest, which no additive model holds. The five shares sum
to 1, and the two hc shares are 0 at levels 0-2. At level 1 the non-linear
share is about 0.2, although its weight is 0.9, because monotone shapes are
mostly linear in the transformed features; at level 2 the shares are about
0.65, 0.05 and 0.29 (linear, non-linear, interaction). At level 3 the medians
over the tuning worlds (`dgp_seed` 0-99) are about 0.54, 0.05, 0.09, 0.09 and
0.24 in the order above, and the two hc shares sum to at least 0.16 in every
one of these worlds. The true frequency of a world depends on none of
`dependence_strength`, `full_year_share` and `covariate_drift`: they change
only the portfolio, and `target_freq` then holds on the reference sample, not
exactly on the portfolio.

Six knobs of the severity have the same values at levels 0-3; level 4 switches
on the Pareto tail. The true severity of a world is built like the true
frequency, from its own random draws of the same kinds of effects, with the
same directions except density, which lowers the severity. It depends on
`dgp_seed`, the severity knobs, the level's structure knobs (`weights`,
`step_share`, `n_interactions`, `interaction_order`) and the knobs of vehicle
models and postcodes (at level 3 the severity has a vehicle-model and a
postcode effect of its own, drawn independently of the frequency's and
weighted by the same two weights), and through its intercept, calibrated with
the expected claims of the reference sample, on the shape of the true
frequency (`signal_strength`, not `target_freq`). With `inflation` above 0 it
also depends on the policy's period. The severity knobs never change the
policies, the true frequency, the claim counts or the split.

| Knob | Meaning | Default | Level 4 |
| --- | --- | --- | --- |
| `target_sev` | mean true severity of a claim on the reference sample (claim-weighted); no source, frozen for 1.x | 2000 | 2000 |
| `sev_signal_strength` | standard deviation of log(mu) | 0.3 | 0.3 |
| `severity_family` | body of the claim-size distribution, `"gamma"` or `"lognormal"`, both with coefficient of variation 1 | `"gamma"` | `"gamma"` |
| `tail_prob` | probability of a Pareto tail spliced above the body; 0 switches it off | 0 | 0.05 |
| `tail_alpha` | Pareto index, in (1, 20]; at 2 or below a single claim can carry a large share of a portfolio's total amount | 2.5 | 2.5 |
| `freq_sev_dependence` | rho in [-1, 1], and above -1/(2 `frailty_var`) when `frailty_var` > 0: amounts scale with the claim-count heterogeneity to the power rho | 0 | 0 |

Three knobs of time are 0 at levels 0-3; they switch on drift and inflation
(see [Dates, drift and the out-of-time split](#dates-drift-and-the-out-of-time-split)).
Level 4 sets moderate values: half the covariate drift of the stress setting
of the drift criterion, and a level trend of -0.03 per year at
`concept_drift` 0.25. Their rates and the level trend are
constants without a source, frozen for insbench 1.x; the level trend is tuned for the drift criterion
on the tuning worlds (D-107 and D-125 in the
[decisions](https://sobsobsobsobsob.github.io/insbench/decisions/)).

| Knob | Meaning | Default | Level 4 |
| --- | --- | --- | --- |
| `covariate_drift` | in [0, 1]: the portfolio's mix drifts with the start date (driver age, vehicle age, density and fuel); a portfolio knob, the truth stays the same function of the features | 0 | 0.5 |
| `concept_drift` | in [0, 1]: the true frequency moves in calendar time towards a second world, with a level trend of -0.12 per year in log(lambda) at 1; the true severity does not drift | 0 | 0.25 |
| `inflation` | r in [0, 1]: annual claims inflation; amounts are multiplied by (1 + r)^t at the claim time t in years since 2021-01-01 | 0 | 0.03 |

Five knobs of the observed data are off at levels 0-3; they switch on the data
defects (see [Data defects and the clean
truth](#data-defects-and-the-clean-truth)). They change only the observed
records: the world, the clean portfolio, the truth, the claims and the split
policies do not depend on them. At level 4 the values are
frozen for insbench 1.x (D-139, D-177):
`duplicate_rate` is below 0.0137, the freMTPL2 bound for zero-claim copies
(D-132), `exposure_error_rate` makes the expected share of recorded exposures
above 1 equal freMTPL2's 0.181 % (D-138), and `missing_rate` and `error_rate`
were set by the tuning rule of spec §13.10 on the tuning worlds (D-140):
0.10 and 0.045, the first candidate for which every model that reads `X`
loses Score on the observed data by at least 4 noise sds in each of the 20
confirmation worlds.

| Knob | Meaning | Default | Level 4 |
| --- | --- | --- | --- |
| `missing_rate` | p in [0, 0.5]: for every eligible column, the probability that a policy's cell is missing, on average over the population | 0 | 0.10 |
| `missing_mechanism` | `"MCAR"`, `"MAR"` or `"MNAR"` (case-sensitive): how the probability depends on the policy; always validated, no effect at `missing_rate` 0 | `"MCAR"` | `"MNAR"` |
| `error_rate` | rho in [0, 1]: the probability that an eligible cell is selected for an input error | 0 | 0.045 |
| `duplicate_rate` | delta in [0, 1]: the probability that a policy has one zero-claim copy record | 0 | 0.01 |
| `exposure_error_rate` | epsilon in [0, 1]: the probability that a policy's recorded exposure is an artefact | 0 | 0.0124 |

Any knob can be overridden; the level supplies the rest. Values are validated
before anything is generated.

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

The ranges, constraints and the generating process behind each knob are in the
[specification](https://sobsobsobsobsob.github.io/insbench/spec/).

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

At level 3 both classes stay on the ten base features, so `1 - additive` also
holds the vehicle-model and postcode effects: the ceilings do not separate
them from the interactions, and level 3 is certified by the shares of the card
instead (spec §12.6). Under concept drift the truth is not a function of the
features alone, so a ceiling is the best time-unaware predictor of its class
on the dataset, and the linear ceiling of level 0 is below 1; covariate drift
alone keeps the meaning of the ceilings (spec §12.8). On a task with data
defects the ceilings use the clean features and the clean exposure of the
policies of `on`; there is no ceiling of the observed data (spec §13.8).

## Reading a Report

All deviances in a frequency `Report` are per policy-year (severity and pure
premium are at the end of this section). `lambda_true` is the true frequency
(under concept drift its average over the policy's period), `pred_rate` the
prediction, `e` the exposure. The definitions are in the
[specification](https://sobsobsobsobsob.github.io/insbench/spec/),
section 8 (§10.7 for severity and pure premium).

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

On a task with data defects (see
[Data defects and the clean truth](#data-defects-and-the-clean-truth)) `e`,
the claim counts and the truth of a row are the clean values of its policy,
not the recorded exposure or the `claim_count` of a copy: `observed_deviance`,
`total_exposure`, `n_claims` and every weight use them. A copy row in `on`
counts its policy's clean values, like any repeated policy, and
`task.clean_data(on)` gives those values for a dataset without repeated
policies.

### Score comparability and noise

A Score depends on the world, the knobs and the number of policies. Scores are
comparable across models on the same task (the same test part), not across
levels, knob settings or sample sizes; what a level allows a model class to
reach is given by the [class ceilings](#class-ceilings) (for the frequency) of
the same test part. The random and the out-of-time split of a task have
different test parts; under drift, the difference between a model's Scores on
the two is what it loses by extrapolating its training period.

A Score also varies with the training sample: between training draws at
200,000 policies the Score of a model has a standard deviation of about 0.01,
so a difference of about 0.02 between two models on one seed is noise. Compare
models over several worlds and seeds: `benchmarks/score_table.py` gives the
ceilings and the Scores of the baselines by level and world,
`benchmarks/learning_curves.py` the Scores against the number of policies, and
`benchmarks/drift_table.py` the Scores out of time against random under drift
(see [benchmarks/README.md](https://github.com/sobsobsobsobsob/insbench/blob/main/benchmarks/README.md)).
At level 4 `score_table.py` gives three Scores per model, fitted and scored on
the clean data of the twin, on the observed data, and fitted on the observed
data but scored on the clean test features.

## Command line

`insbench generate` writes a task to a directory: `policies`, `claims` and
`truth` as CSV (or Parquet with `--format parquet`, which needs the `parquet`
extra) and the card as `card.json`; when the task has postcodes
(`n_postcodes` > 0, as at levels 3 and 4), also `postcodes`, the
`postcode_table` of the task. The policies table is `Dataset.to_frame()`,
with `start_date` last, and the claims table ends with `claim_date`. When a
defect knob is positive (as at level 4), `policies` holds the observed
records of `task.data`, copies included, `claims` the claims of the policies,
each once, and `truth` one row per record (a copy under its own id, with the
truth of its policy); one more table, `policies_clean`
(`task.clean_data(task.data).to_frame()`), holds the clean policies, the same
bytes as the `policies` of the task with every defect knob at 0. Comparing
the two policies tables by `policy_id` (a copy with the policy `policy_id` −
1000000000) shows every defect. `python -m insbench` is the same program.

```bash
insbench generate --out data --level 2 --n-policies 200000 --dgp-seed 7 --seed 42 \
    --set tail_prob=0.05 severity_family=lognormal
insbench generate --out data3 --level 3 --n-policies 20000    # also writes postcodes.csv
insbench generate --out data4 --level 4 --n-policies 20000    # also policies_clean.csv
insbench generate --out data2m --level 2 --set missing_rate=0.05 missing_mechanism=MAR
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

A missing value is an empty field. When `missing_rate` is above 0, the four
integer columns that can be missing (`licence_years`, `bonus_malus`,
`vehicle_age`, `vehicle_power`, float64 in memory) are written as integers,
with an empty field for NaN. No other column is affected, and no table of a task
without data defects.
`pandas.read_csv` infers the dtypes; pass the card's
`corruption["missing"]["dtypes"]` as `dtype`: the four integer columns then
come back as float64 with NaN, as the task holds them, and the categorical
columns as categoricals whose categories are the labels found in the file,
sorted and unordered (in the task `area` is ordered and `fuel` lists petrol,
diesel, hybrid). To get the task's categories and order, rebuild them with
the categories in `card.feature_dag["features"][<column>]["categories"]`
(`ordered=True` for `area`), as described below for `vehicle_model` and
`postcode`. Parquet keeps the dtypes and writes NaN as a null.

Dates are written as `YYYY-MM-DD`; `pandas.read_csv(..., parse_dates=["start_date"])`
(or `["claim_date"]`) reads them back, and `Dataset` accepts a `datetime64`
column of any unit as `start_date`. From CSV the columns `vehicle_model` and
`postcode` come back as strings, which `PoissonGLM`, `PoissonGAM` and
`PoissonGLMM` refuse: rebuild them as categoricals with the catalogue's
categories, `pandas.Categorical(frame["postcode"],
categories=postcode_table(n).postcode.cat.categories)` and, for the vehicle
models, `card.feature_dag["features"]["vehicle_model"]["categories"]`. Parquet
keeps the categoricals.

## Reproducibility

`dgp_seed` chooses the world: the coefficients, shapes and interactions of the
true frequency and of the true severity, the effects of the vehicle models and
the random field of the postcodes, and under concept drift the second world.
`seed` chooses the sample drawn from it: start dates, features, exposure,
claim counts, claim dates, claim amounts, the random split and the data
defects. The data defects do not depend on `dgp_seed`. The out-of-time split
uses no random numbers: it follows from the start dates. The same insbench
version with the same level, overrides, `n_policies`, `dgp_seed` and `seed`
produces the same data (floats to a relative tolerance of 1e-10) on every
platform and numpy release that the page
[Stability](https://sobsobsobsobsob.github.io/insbench/stability/)
lists as verified; golden tests check this. The first `n` policies, and their
observed records, do not change when `n_policies` grows (the splits do). The
geometry of the postcodes depends on `n_postcodes` alone, the same in every
world.

The card records the versions (insbench, numpy and its own schema version),
knobs and seeds, so
`make_task(card.level, n_policies=card.n_policies, dgp_seed=card.dgp_seed, seed=card.seed, overrides=card.knobs)`
rebuilds the task, its observed records included, with the same insbench
version. From 1.0.0 on, generated data do not change within a major version
([Stability](https://sobsobsobsobsob.github.io/insbench/stability/)).
Changes of the generated data before 1.0 are listed under "Data changes" in
[CHANGELOG.md](https://github.com/sobsobsobsobsob/insbench/blob/main/CHANGELOG.md).

## Licences and disclaimer

- Source code: [MIT](https://github.com/sobsobsobsobsob/insbench/blob/main/LICENSE).
- Generated data (policy and truth tables, world cards): public domain under
  [CC0 1.0](https://github.com/sobsobsobsobsob/insbench/blob/main/DATA_LICENSE).

Synthetic data from insbench reflects the assumptions of the generator, not
real insurance risk. **Do not use it to set real premiums.**

## Further reading

- [Quickstart](https://sobsobsobsobsob.github.io/insbench/quickstart/): the whole path from a task to a Score.
- [Suite](https://sobsobsobsobsob.github.io/insbench/suite/): the frozen task suite, its files and its cells.
- [Results](https://sobsobsobsobsob.github.io/insbench/results/): the baselines on its open tasks.
- [How to submit](https://sobsobsobsobsob.github.io/insbench/leaderboard/submit/) and the
  [rules](https://sobsobsobsobsob.github.io/insbench/leaderboard/rules/) of the leaderboard.
- [Limitations](https://sobsobsobsobsob.github.io/insbench/limitations/): what insbench does not show.
- [SECURITY.md](https://github.com/sobsobsobsobsob/insbench/blob/main/SECURITY.md): how to report a weakness of the benchmark in
  private.
- [Specification](https://sobsobsobsobsob.github.io/insbench/spec/): the data generating process and the metrics.
- [Decisions](https://sobsobsobsobsob.github.io/insbench/decisions/): design decisions with alternatives and reasons.
- [notebooks/glm_gam_gbm_levels_0_2.ipynb](https://github.com/sobsobsobsobsob/insbench/blob/main/notebooks/glm_gam_gbm_levels_0_2.ipynb):
  GLM, GAM and GBM on levels 0-2.
- [benchmarks/README.md](https://github.com/sobsobsobsobsob/insbench/blob/main/benchmarks/README.md): generation time and memory,
  ceilings and Scores by level, world and target (`score_table.py`), learning
  curves of the baselines (`learning_curves.py`), the realism report of
  generated portfolios (`realism.py`), the Scores out of time against
  random under drift (`drift_table.py`), and the tuning rule of the level-4
  preset (`level4_tuning.py`).
- [Calibration](https://sobsobsobsobsob.github.io/insbench/calibration/): calibration targets, their
  sources, and the statistics the generator achieves.
- [CONTRIBUTING.md](https://github.com/sobsobsobsobsob/insbench/blob/main/CONTRIBUTING.md): development setup, checks and workflow.
