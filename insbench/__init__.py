"""insbench: synthetic insurance datasets with known ground truth.

The public API is `make_task`, `list_levels`, `Task`, `Dataset`, `Report`,
`Ceilings`, `Card` and `postcode_table` (the coordinates of the postcodes of
a task with a ``postcode`` column); the baseline models live in
`insbench.baselines`.
Everything else is internal and may change without notice.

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

from insbench.card import Card
from insbench.ceilings import Ceilings
from insbench.config import list_levels
from insbench.geography import postcode_table
from insbench.metrics import Report
from insbench.task import Dataset, Task, make_task

__version__ = "0.3.0.dev0"

__all__ = [
    "Card",
    "Ceilings",
    "Dataset",
    "Report",
    "Task",
    "__version__",
    "list_levels",
    "make_task",
    "postcode_table",
]
