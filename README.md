# insbench

**Status: pre-alpha.** Version 0.1 ("Frequency") is in development: claim
frequency on difficulty levels 0-2. Severity, geography and drift arrive in later
versions; see [the roadmap](docs/PROJECT_OVERVIEW.md) (in Russian).

insbench generates synthetic motor-insurance portfolios in which the true
expected claim frequency of every policy is known, and scores frequency models
against that truth. It is a task generator, not a fixed dataset: a *world* (the
true frequency as a function of the policy features) is defined by a difficulty
level, a few knobs and a `dgp_seed`, and any number of portfolios can be drawn
from it.

Because the truth is known, a model is scored by how far its predictions are
from the best possible prediction (the *oracle*), not only by its fit to noisy
observed claim counts. This makes it possible to compare a GLM, a GAM and a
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
  data: 10 features, 55,526.5 policy-years, 5,544 claims (observed frequency 0.0998, target_freq 0.1)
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
insbench report: 20,000 policies, 11,050.0 policy-years, 1,128 claims
-----------------------------------------------------------------------------
score                          0.9315    1 = oracle, 0 = best constant
excess                         0.001680  expected deviance above the oracle
best_constant_excess           0.024534  excess of the constant 0.100188
observed_deviance              0.527821  mean Poisson deviance of the counts
oracle_observed_deviance       0.525926  the same for lambda_true
gini                           0.2509    ranking by pred_rate
oracle_gini                    0.2607    ranking by lambda_true
gini_ratio                     0.9623    gini / oracle_gini
calibration.overall            0.9923    sum(e * pred) / sum(e * lambda_true)
calibration.max_abs_log_ratio  0.0680    over the deciles below
-----------------------------------------------------------------------------
calibration by exposure-weighted decile of pred_rate (1 = lowest):
decile              1     2     3     4     5     6     7     8     9    10
by_decile       0.934 0.947 0.958 0.969 0.975 0.989 1.007 1.025 1.035 0.994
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
PoissonGAM        0.932
LightGBMPoisson   0.809
PoissonGLM        0.502
Null             -0.000
```

Level 1 has smooth non-linear effects, so the GAM wins and the GLM, which is
linear in each numeric feature, falls far behind. `Null` is slightly below 0
because the training mean differs a little from the best constant of the test
part.

Print the card of the task: how it was generated, its knobs and the statistics
achieved. `card.to_json()` gives the complete card, including the full world,
as strict JSON.

```python
card = task.card()
print(card)
```

```text
insbench world card: level 1, 100,000 policies, dgp_seed 7, seed 42
generated with insbench 0.1.0.dev0 and numpy 2.5.3
knobs:
  target_freq = 0.1
  signal_strength = 0.45
  weights = [0.4, 0.6, 0.0]
  ...
calibration achieved:
  n_claims = 5544
  total_exposure = 55526.5
  observed_frequency = 0.0998443
  expected_frequency = 0.0999957
  ...
data licence: CC0-1.0
Synthetic data generated by insbench. It reflects the assumptions of the generator, not real insurance risk, and must not be used to set real premiums.
```

The true frequency itself is available for analysis (never give it to a model):

```python
print(task.truth(test).head(3))
```

```text
   policy_id  lambda_true
0         10     0.064600
1         28     0.141638
2         40     0.081974
```

The notebook [notebooks/glm_gam_gbm_levels_0_2.ipynb](notebooks/glm_gam_gbm_levels_0_2.ipynb)
runs the same comparison on all three levels and shows why the order of the
models changes.

## Levels

`insbench.list_levels()` lists the levels, their preset knobs and the baseline
expected to win. Levels 3 and 4 are listed but raise `NotImplementedError`
until their version.

| Level | Name | What the world contains | Expected winner |
| --- | --- | --- | --- |
| 0 | `glm` | Log-linear world: linear effects of the numeric features and one-hot effects of the categorical ones, so a Poisson GLM is correctly specified and scores close to the oracle. | `PoissonGLM` |
| 1 | `smooth` | Smooth non-linearities: most of the signal is in smooth shapes of the numeric features that a linear predictor cannot follow; no interactions, no steps. | `PoissonGAM` |
| 2 | `interactions` | Interactions: pairwise interactions that no additive model can represent, step functions and ten noise features. | `LightGBMPoisson` |
| 3 | `geography` | Hundreds of vehicle models and postcodes with spatially correlated risk (insbench 0.3). | hierarchical or smoothing models |
| 4 | `real_life` | Level 3 plus a heavy severity tail, drift and data defects (insbench 0.4). | none (robustness is checked) |

Preset knobs of the available levels:

| Knob | Meaning | Level 0 | Level 1 | Level 2 |
| --- | --- | --- | --- | --- |
| `target_freq` | mean true annual frequency (exposure-weighted) | 0.1 | 0.1 | 0.1 |
| `signal_strength` | standard deviation of log(lambda) | 0.6 | 0.45 | 0.6 |
| `weights` | variance shares of the linear, smooth and interaction components | (1, 0, 0) | (0.4, 0.6, 0) | (0.3, 0.3, 0.4) |
| `n_interactions` | number of interaction terms | 0 | 0 | 3 |
| `interaction_order` | 2 (pairs) or 3 (triples) | 2 | 2 | 2 |
| `step_share` | share of step functions within the smooth component | 0 | 0 | 0.3 |
| `frailty_var` | variance of the unobserved heterogeneity of claim counts | 0.1 | 0.3 | 0.3 |
| `n_noise_features` | number of `aux_*` columns without effect | 0 | 0 | 10 |
| `dependence_strength` | strength of the dependence between features | 1.0 | 1.0 | 1.0 |
| `full_year_share` | share of policies with a full year of exposure | 0.25 | 0.25 | 0.25 |

Any knob can be overridden; the level supplies the rest. Values are validated
before anything is generated, and knobs of later versions (for example
`tail_prob`) raise `NotImplementedError`.

```python
task2 = make_task(
    level=2, n_policies=10_000, overrides={"n_noise_features": 50, "frailty_var": 0.0}
)
print(task2)
```

```text
Task(level=2 'interactions', n_policies=10,000, dgp_seed=0, seed=0)
  overrides: frailty_var=0.0, n_noise_features=50
  data: 60 features, 5,535.5 policy-years, 563 claims (observed frequency 0.1017, target_freq 0.1)
```

The ranges, constraints and the generating process behind each knob are in
[docs/spec.md](docs/spec.md).

## Reading a Report

All deviances in a `Report` are per policy-year. `lambda_true` is the true
frequency, `pred_rate` the prediction, `e` the exposure. The definitions are in
[docs/spec.md](docs/spec.md), section 8.

- **`excess`**: the expected Poisson deviance of the prediction minus that of
  the true frequency, computed from `lambda_true` rather than from the observed
  counts, so it contains no claim noise. It is 0 only for the oracle and
  positive for every other prediction.
- **`score`**: `1 - excess / best_constant_excess`. 1 is the oracle, 0 the best
  constant prediction, a negative value is worse than the best constant. It is
  comparable across worlds and levels; it is undefined (NaN) only if all true
  frequencies are equal.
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

## Reproducibility

`dgp_seed` chooses the world: the coefficients, shapes and interactions of the
true frequency. `seed` chooses the sample drawn from it: features, exposure,
claim counts and the split. The same insbench version with the same level,
overrides, `n_policies`, `dgp_seed` and `seed` produces the same data on every
supported operating system and numpy version; golden tests in CI check this.
The first `n` policies do not change when `n_policies` grows (the split does).

The card records the versions, knobs and seeds, so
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
  and Score tables by level and world.
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup, checks and workflow.
