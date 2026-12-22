# Quickstart

The code blocks of this page form one Python session; run them in order. They are executed by
the test suite (`tests/test_docs.py`), so what they print is what insbench prints. The sizes
are small so that the whole page runs in a few seconds; the README and the stage reports use
100,000 to 200,000 policies, where Scores are much less noisy.

## Levels

A task has a difficulty level from 0 to 4. Each level is a preset of knobs; every knob can be
overridden.

```pycon
>>> from insbench import list_levels, make_task
>>> levels = list_levels()
>>> list(levels["name"])
['glm', 'smooth', 'interactions', 'geography', 'real_life']
```

Level 0 is log-linear (a GLM can be perfect), level 1 adds smooth non-linear effects, level 2
interactions, level 3 hundreds of vehicle models and postcodes with spatially correlated risk,
and level 4 calendar drift, claims inflation, a heavy severity tail and data defects. The
columns of `list_levels()` may grow in a minor release; select them by name.

## A task and its data

`dgp_seed` fixes the world (the true frequency and severity as functions of the features);
`seed` fixes the portfolio drawn from it.

```pycon
>>> task = make_task(level=1, n_policies=20_000, dgp_seed=7, seed=42)
>>> task.level, task.dgp_seed, task.seed
(1, 7, 42)
>>> data = task.data
>>> len(data)
20000
>>> list(data.X.columns)
['driver_age', 'licence_years', 'bonus_malus', 'vehicle_age', 'vehicle_power', 'vehicle_brand', 'fuel', 'region', 'density', 'area']
>>> int(data.claim_count.sum()), round(float(data.exposure.sum()), 1)
(1114, 11154.3)
>>> task.knobs["target_freq"], task.knobs["signal_strength"]
(0.1, 0.6)
```

`task.data` builds a new `Dataset` at each access; assign it to a variable. A `Dataset` holds
the policy ids, the features `X`, the exposure in years, the claim counts, the claims table
with one row per claim (amount and date) and the start dates.

## Split, predict, evaluate

`split` returns a training and a test part (by default a random split with 20 % test
policies). A model predicts the annual claim frequency of each test policy; `evaluate` scores
it against the truth.

```pycon
>>> from insbench.baselines import Null, Oracle
>>> train, test = task.split()
>>> len(train), len(test)
(16000, 4000)
>>> oracle = task.evaluate(Oracle(task).fit(train).predict(test), on=test)
>>> oracle.score
1.0
>>> constant = task.evaluate(Null().fit(train).predict(test), on=test)
>>> abs(constant.score) < 0.01
True
>>> constant.n_policies, constant.n_claims
(4000, 216)
```

The prediction is passed by position and the dataset by the keyword `on`. A `Report` holds the
Score, the expected deviance above the oracle (`excess`), the Gini of the prediction and of the
oracle, and the calibration by decile; `print(report)` shows them as a table and
`report.to_dict()` returns them for storage.

## The truth

The truth of every policy is known: the expected claim frequency `lambda_true`, the expected
amount of one claim `mu_true` and the pure premium `pp_true`.

```pycon
>>> truth = task.truth(test)
>>> list(truth.columns)
['policy_id', 'lambda_true', 'mu_true', 'pp_true']
>>> bool((Oracle(task).fit(train).predict(test) == truth["lambda_true"].to_numpy()).all())
True
```

## Ceilings

The ceiling of a model class is the best Score that class can reach on this test part: the
linear ceiling for log-linear models (a GLM), the additive ceiling for models with one smooth
function per feature (a GAM).

```pycon
>>> ceilings = task.ceilings(on=test)
>>> round(ceilings.linear, 2), round(ceilings.additive, 2)
(0.85, 1.0)
```

Level 1 has no interactions, so an additive model can reach the oracle, while a log-linear
model cannot.

## Severity and pure premium

The same task scores predictions of the mean amount of one claim and of the pure premium (the
expected amount per year of exposure). A `Null` model predicts a constant for each target.

```pycon
>>> severity = Null(target="severity").fit(train).predict(test)
>>> task.evaluate_severity(severity, on=test).score < 0.01
True
>>> premium = Null(target="pure_premium").fit(train).predict(test)
>>> task.evaluate_pure_premium(premium, on=test).score < 0.01
True
```

## Dates and the out-of-time split

Every policy has a start date in the five years from 2021-01-01, and every claim a date.
`split("out_of_time", 0.2)` puts the latest 20 % of the policies by start date in the test
part.

```pycon
>>> early, late = task.split("out_of_time", 0.2)
>>> len(early), len(late)
(16000, 4000)
>>> bool(early.start_date.max() <= late.start_date.min())
True
```

At levels 0–3 the world does not change over time; level 4 adds covariate drift, concept drift
and claims inflation, so a model fitted on early policies loses Score on late ones.

## Data defects

At level 4 the records that a model sees have missing values, input errors, duplicate records
and exposure artefacts, while the truth and the evaluation stay clean. `clean_data` returns
the same policies without defects.

```pycon
>>> task4 = make_task(level=4, n_policies=5_000, dgp_seed=7, seed=42)
>>> observed = task4.data
>>> clean = task4.clean_data(observed)
>>> len(observed), len(clean)
(5052, 5000)
>>> int(observed.X.isna().any(axis=1).sum())
2031
>>> bool(clean.X.isna().any(axis=None))
False
```

The 52 extra records are copies of policies (duplicates without claims); a model fitted on the
observed records must cope with them.

## A fitted model

The baseline models need the extra `baselines` (statsmodels, patsy and lightgbm). On the
level-1 task a GLM can reach at most the linear ceiling (0.85) and a GAM the additive ceiling
(1.0); fitted on 16,000 training policies, each stays below the ceiling of its class, and the
gap is what it loses to estimation on a finite sample:

<!-- requires: statsmodels patsy -->
```pycon
>>> from insbench.baselines import PoissonGAM, PoissonGLM
>>> glm = PoissonGLM().fit(train)
>>> round(task.evaluate(glm.predict(test), on=test).score, 2)
0.75
>>> gam = PoissonGAM().fit(train)
>>> round(task.evaluate(gam.predict(test), on=test).score, 2)
0.81
```

Baseline numbers are results, not part of the stability contract: they may differ in the last
digits between versions of statsmodels and of the linear-algebra library.

## Fixed tasks for comparison

If you want to compare your results with those of others, use the tasks of a frozen
[suite](suite.md) instead of seeds of your own. `open_task` makes one of its open tasks. This
namespace is provisional: it may change in a minor release.

```pycon
>>> from insbench.suite import get_suite, open_task
>>> [spec.task for spec in get_suite("suite-2027.1").select(cell="L1", visibility="open")]
['L1-O01', 'L1-O02', 'L1-O03', 'L1-O04', 'L1-O05', 'L1-O06', 'L1-O07', 'L1-O08']
>>> fixed = open_task("L1-O01", suite="suite-tiny")
>>> fixed.level, len(fixed.data)
(1, 2000)
```

`suite-tiny` is a small suite for trying things out. The tasks of `suite-2027.1` have 200,000
policies each.

## The command line

The command `insbench` (also `python -m insbench`) writes the data of a task to files:

```bash
insbench levels
insbench generate --out data --level 1 --n-policies 20000 --dgp-seed 7 --seed 42
```

See [the command line](api/cli.md) for the options and the files.
