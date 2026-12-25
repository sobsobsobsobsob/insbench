# insbench

insbench generates synthetic motor-insurance portfolios in which the true expected claim
frequency and the true expected claim severity of every policy are known, and scores
frequency, severity and pure-premium models against that truth. It is a task generator, not a
fixed dataset: a *world* (the true frequency and severity as functions of the policy features)
is defined by a difficulty level, a few knobs and a `dgp_seed`, and any number of portfolios
can be drawn from it.

Because the truth is known, a model is scored by how far its predictions are from the best
possible prediction (the *oracle*), not only by its fit to noisy observed claims, and the best
Score a whole model class can reach (its *ceiling*) can be computed. A Score of 1 is the
oracle, 0 is the best constant prediction.

!!! note "Status"
    insbench is stable since version 1.0.0: the data of levels 0–4 never change within major
    version 1 ([Stability](stability.md)). The 48 open tasks of the [suite](suite.md)
    `suite-2027.1` can be used from the package, and the provisional command
    `insbench suite fetch` downloads the files of these and of the 72 hidden tasks. The
    leaderboard of this suite is not open: it opens after the release of 1.0.0. Until then a
    practice round scores `suite-practice`: [how to submit](leaderboard/submit.md).

## Install

insbench needs Python 3.11 or newer:

```bash
pip install insbench
pip install "insbench[baselines]"
pip install "insbench[parquet]"
```

The first line installs the generator and the metrics (with numpy, scipy and pandas), the second
also the baseline models (statsmodels, patsy, lightgbm), the third also the Parquet output of the
command line (pyarrow).

On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.

To work on insbench itself, install it from a clone of the
[repository](https://github.com/sobsobsobsobsob/insbench):

```bash
pip install -e ".[dev,baselines,parquet]"
pip install -e ".[docs]"
```

The second line adds what builds this site (mkdocs-material, mkdocstrings).

## A first task

Make a task at level 1 (smooth non-linear effects) with 20,000 policies, split it, and score
the two ends of every comparison: the oracle and a constant prediction.

```pycon
>>> from insbench import make_task
>>> from insbench.baselines import Null, Oracle
>>> task = make_task(level=1, n_policies=20_000, dgp_seed=7, seed=42)
>>> train, test = task.split()
>>> len(train), len(test)
(16000, 4000)
>>> task.evaluate(Oracle(task).fit(train).predict(test), on=test).score
1.0
>>> constant = task.evaluate(Null().fit(train).predict(test), on=test)
>>> abs(constant.score) < 0.01
True
```

`dgp_seed` fixes the world and `seed` the portfolio drawn from it; the same call returns the
same data in every 1.x release in a verified environment ([Stability](stability.md)).

## Where to go next

- [Quickstart](quickstart.md): data, truth, ceilings, the three targets, dates and data defects.
- [Suite](suite.md): the frozen task suite `suite-2027.1` with open and hidden worlds, and an
  example from the data to a submission file.
- [Leaderboard](leaderboard/index.md): how to [submit](leaderboard/submit.md) and the
  [rules](leaderboard/rules.md).
- [API reference](api/index.md) and [Stability](stability.md): what is public and what a
  release may change.
- [Limitations](limitations.md): the scope and the known limitations of insbench 1.x.
- [Acceptance](acceptance.md): how v1.0 is accepted, with its results as measured.
- The reference record: the [specification](spec.md), the [decisions](decisions.md) and the
  [calibration targets](calibration.md).

## Licences and disclaimer

The code is under the MIT licence; generated data are under CC0 1.0. The data are synthetic:
no generated number describes a real insurer, portfolio or tariff, and a rank on the
leaderboard says nothing about real pricing.
