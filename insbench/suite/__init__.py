"""Provisional (spec §14): the frozen benchmark suites of insbench.

A *suite* is a frozen list of tasks (`get_suite`, `list_suites`): open tasks,
whose seeds, truth and test labels are published and which `open_task`
rebuilds, and hidden tasks, whose seeds derive from a secret key and whose
test labels are never published. `load_part` reads one part of a published
task as an `insbench.Dataset`; `verify` checks published or regenerated files
against the suite's manifest.

`write_predictions` and `finalize_submission` write a submission,
`read_submission` checks one as the leaderboard does, and `score_submission`
scores it against truth tables.

Everything in this package is provisional (D-175): names and behaviour may
change in a minor release. The types that the signatures of the functions name
(``Manifest``, ``Submission``, ``SubmissionError``, ``Problem``, ``Rules``,
``CellScore``, ``TruthSource``, ``TruthTable``, ``SuiteMismatch``) can be
imported from here but are not in ``__all__``. Everything else is internal,
including everything that touches a key.
"""

from insbench.suite._build import open_task
from insbench.suite._definition import SuiteDefinition, TaskSpec, get_suite, list_suites
from insbench.suite._files import load_part
from insbench.suite._manifest import Manifest as Manifest
from insbench.suite._manifest import SuiteMismatch as SuiteMismatch
from insbench.suite._manifest import verify
from insbench.suite._scoring import CellScore as CellScore
from insbench.suite._scoring import Rules as Rules
from insbench.suite._scoring import score_submission
from insbench.suite._submission import Problem as Problem
from insbench.suite._submission import Submission as Submission
from insbench.suite._submission import SubmissionError as SubmissionError
from insbench.suite._submission import finalize_submission, read_submission, write_predictions
from insbench.suite._truth import TruthSource as TruthSource
from insbench.suite._truth import TruthTable as TruthTable

__all__ = [  # noqa: RUF022 (the order of spec §14.10.4)
    "list_suites",
    "get_suite",
    "TaskSpec",
    "SuiteDefinition",
    "open_task",
    "load_part",
    "verify",
    "write_predictions",
    "finalize_submission",
    "read_submission",
    "score_submission",
]
