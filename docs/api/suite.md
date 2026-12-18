# insbench.suite (provisional)

`insbench.suite` reads, verifies and scores the task suites (spec §14.4–§14.8). It is
**provisional** as a whole: it may change in a minor release, and each change is listed in the
changelog ([Stability](../stability.md)). The file formats of a published suite are fixed by
the suite itself, not by this namespace.

!!! note "To be completed by the packages SUITE-A, SUBMIT and CLI"
    The namespace does not exist yet in this development version. The package CLI, which owns
    its final exports, adds the reference entries of this page. The names below are those of
    the specification (spec §14.10.4); the specification's signatures are normative until then.

| Name | What it does | Specified in |
| --- | --- | --- |
| `list_suites` | the names of the suites shipped with the package: `suite-2027.1`, `suite-practice`, `suite-tiny` | spec §14.4 |
| `get_suite` | the definition of a suite: its cells and tasks | spec §14.4 |
| `TaskSpec` | one task of a suite definition | spec §14.4 |
| `SuiteDefinition` | a suite definition, with `task(label)` and `select(cell=..., visibility=...)` | spec §14.4 |
| `open_task` | the `Task` of an open task of a suite, rebuilt with the public seeds | spec §14.4 |
| `load_part` | the training or the test part of a task, read from the published files as a `Dataset`; the test part of a hidden task has no claim counts (an unlabelled part) | spec §14.6 |
| `verify` | checks published files, or a rebuild, against the manifest of a suite | spec §14.6 |
| `write_predictions` | writes the prediction file of one task and target in the submission format | spec §14.7 |
| `finalize_submission` | writes `submission.json` of a submission directory | spec §14.7 |
| `read_submission` | reads and validates a submission directory (the error codes E1xx–E3xx) | spec §14.7 |
| `score_submission` | scores a submission per cell under a rule version | spec §14.8 |

The types that appear in these signatures (`Manifest`, `TruthSource`, `TruthTable`,
`Submission`, `SubmissionError`, `Problem`, `Rules`, `CellScore`, `SuiteMismatch`) are
reachable as `insbench.suite.<name>` and are provisional with the namespace. Everything that
touches a key stays internal.
