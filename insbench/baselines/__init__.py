"""Baseline models of frequency, severity and pure premium, the oracle and coefficient recovery.

Every model has ``fit`` on a training `insbench.Dataset` and ``predict`` for
another (the `Model` protocol); what it predicts is its target (spec §8.6,
§10.8):

* the annual claim frequency (`FrequencyModel`; scored by
  `insbench.Task.evaluate`): `Null`, `PoissonGLM`, `PoissonGAM`,
  `PoissonGLMM`, `LightGBMPoisson`;
* the mean amount of one claim (`insbench.Task.evaluate_severity`):
  `GammaGLM`, ``Null(target="severity")``;
* the pure premium, the expected claim amount per year
  (`insbench.Task.evaluate_pure_premium`): `LightGBMTweedie`,
  ``Null(target="pure_premium")``, or the product of a frequency and a
  severity prediction.

`Oracle` returns the truth of a task for any of the three targets and marks
the upper end of every comparison. `coefficient_recovery` compares a fitted
GLM with the true coefficients of a log-linear world, for the frequency
(`PoissonGLM`) or the severity (`GammaGLM`).

Importing this package needs only the core dependencies, and so does
`PoissonGLMM`. `PoissonGLM`, `PoissonGAM` and `GammaGLM` need statsmodels
(and patsy for `PoissonGAM`), `LightGBMPoisson` and `LightGBMTweedie` need
lightgbm; they say so when they are created: ``pip install
'insbench[baselines]'``.

Examples
--------
>>> from insbench import make_task
>>> from insbench.baselines import Null, Oracle
>>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
>>> train, test = task.split()
>>> task.evaluate(Oracle(task).fit(train).predict(test), on=test).score
1.0
>>> bool(task.evaluate(Null().fit(train).predict(test), on=test).score < 0.0)
True
>>> severity = Null(target="severity").fit(train).predict(test)
>>> bool(task.evaluate_severity(severity, on=test).score <= 0.0)
True
"""

from insbench.baselines._base import FrequencyModel, Model
from insbench.baselines.gam import PoissonGAM
from insbench.baselines.gamma import GammaGLM
from insbench.baselines.glm import PoissonGLM
from insbench.baselines.glmm import PoissonGLMM
from insbench.baselines.lgbm import LightGBMPoisson, LightGBMTweedie
from insbench.baselines.null import Null
from insbench.baselines.oracle import Oracle
from insbench.baselines.recovery import CoefficientRecovery, coefficient_recovery

__all__ = [
    "CoefficientRecovery",
    "FrequencyModel",
    "GammaGLM",
    "LightGBMPoisson",
    "LightGBMTweedie",
    "Model",
    "Null",
    "Oracle",
    "PoissonGAM",
    "PoissonGLM",
    "PoissonGLMM",
    "coefficient_recovery",
]
