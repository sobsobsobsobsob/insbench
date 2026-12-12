"""Baseline claim-frequency models, the oracle and the coefficient-recovery check.

`Null`, `PoissonGLM`, `PoissonGAM` and `LightGBMPoisson` are models: ``fit`` on
a training `insbench.Dataset`, ``predict`` annual claim frequencies for another.
`Oracle` returns the truth of a task and marks the upper end of every
comparison. `coefficient_recovery` compares a fitted GLM with the true
coefficients of a log-linear world. `FrequencyModel` is the protocol all models
follow.

Importing this package needs only the core dependencies. `PoissonGLM` and
`PoissonGAM` need statsmodels (and patsy), `LightGBMPoisson` needs lightgbm;
they say so when they are created: ``pip install 'insbench[baselines]'``.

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
"""

from insbench.baselines._base import FrequencyModel
from insbench.baselines.gam import PoissonGAM
from insbench.baselines.glm import PoissonGLM
from insbench.baselines.lgbm import LightGBMPoisson
from insbench.baselines.null import Null
from insbench.baselines.oracle import Oracle
from insbench.baselines.recovery import CoefficientRecovery, coefficient_recovery

__all__ = [
    "CoefficientRecovery",
    "FrequencyModel",
    "LightGBMPoisson",
    "Null",
    "Oracle",
    "PoissonGAM",
    "PoissonGLM",
    "coefficient_recovery",
]
