"""insbench: synthetic insurance datasets with known ground truth.

The public API (spec §14.10) is the 14 names of this package, `make_task`,
`list_levels`, `postcode_table`, `Task`, `Dataset`, `Report`,
`Calibration`, `Ceilings`, `Card`, `WorldError`, `ReproducibilityWarning`,
`evaluate`, `evaluate_severity` and `evaluate_pure_premium`, with
``__version__``, and the baseline models of `insbench.baselines`; the
namespace ``insbench.suite`` is provisional. Every other module is internal,
whether or not its name starts with an underscore (``insbench.card``,
``insbench.config``, ``insbench.metrics``, ``insbench.task``, the submodules
of ``insbench.baselines`` and the rest): it may change in any release.
``docs/stability.md`` states the stability contract.

Examples
--------
>>> from insbench import make_task
>>> task = make_task(level=0, n_policies=1_000, dgp_seed=7, seed=42)
>>> train, test = task.split()
>>> report = task.evaluate([0.1] * len(test), on=test)  # a constant prediction
>>> report.n_policies
200
>>> round(task.ceilings(on=test).linear, 9)  # the best Score of a log-linear model
1.0
"""

from insbench._numpy import ReproducibilityWarning
from insbench.card import Card
from insbench.ceilings import Ceilings
from insbench.components import WorldError
from insbench.config import list_levels
from insbench.geography import postcode_table
from insbench.metrics import (
    Calibration,
    Report,
    evaluate,
    evaluate_pure_premium,
    evaluate_severity,
)
from insbench.task import Dataset, Task, make_task

__version__ = "1.0.1.dev0"

__all__ = [
    "Calibration",
    "Card",
    "Ceilings",
    "Dataset",
    "Report",
    "ReproducibilityWarning",
    "Task",
    "WorldError",
    "__version__",
    "evaluate",
    "evaluate_pure_premium",
    "evaluate_severity",
    "list_levels",
    "make_task",
    "postcode_table",
]
