"""Provisional (spec §14): the frozen benchmark suites of insbench.

A *suite* is a frozen list of tasks (`get_suite`, `list_suites`): open tasks,
whose seeds, truth and test labels are published and which `open_task`
rebuilds, and hidden tasks, whose seeds derive from a secret key and whose
test labels are never published. `load_part` reads one part of a published
task as an `insbench.Dataset`; `verify` checks published or regenerated files
against the suite's manifest.

Everything in this package is provisional (D-175): names and behaviour may
change in a minor release. Everything outside ``__all__`` is internal,
including everything that touches a key.
"""

from insbench.suite._build import open_task
from insbench.suite._definition import SuiteDefinition, TaskSpec, get_suite, list_suites
from insbench.suite._files import load_part
from insbench.suite._manifest import verify

__all__ = [  # noqa: RUF022 (the order of spec §14.10.4)
    "list_suites",
    "get_suite",
    "TaskSpec",
    "SuiteDefinition",
    "open_task",
    "load_part",
    "verify",
]
