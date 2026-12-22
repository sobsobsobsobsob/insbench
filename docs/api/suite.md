# insbench.suite (provisional)

`insbench.suite` gives access to the frozen [task suites](../suite.md): it makes the open tasks,
reads and verifies the published files, and writes, checks and scores submissions to the
[leaderboard](../leaderboard/submit.md).

The namespace is **provisional** as a whole (spec §14.10.4, D-175). Names and behaviour may change
in a minor release, without a deprecation cycle; each change is listed in the changelog
([Stability](../stability.md)). The data and the file formats of a published suite do not depend on
this: the suite itself fixes them.

| To do this | Use |
| --- | --- |
| see which suites, cells and tasks exist | `list_suites`, `get_suite` |
| work with an open task, without a download | `open_task` |
| read the files of an open or hidden task | `load_part` |
| check files, or your installation, against the manifest | `verify` |
| write a submission | `write_predictions`, `finalize_submission` |
| check and score a submission | the command [`insbench suite check-submission`](cli.md#check-submission) |

There are no functions here to build a suite, to download one or to use a key. These are commands:
[`insbench suite`](cli.md#insbench-suite-provisional).

## Suites and tasks

::: insbench.suite.list_suites

::: insbench.suite.get_suite

::: insbench.suite.SuiteDefinition

::: insbench.suite.TaskSpec

::: insbench.suite.open_task

## Published files

::: insbench.suite.load_part

::: insbench.suite.verify

## Submissions

The [worked example](../suite.md#from-the-data-to-a-submission-file) uses the first two functions.

::: insbench.suite.write_predictions

::: insbench.suite.finalize_submission

`read_submission` and `score_submission` are what the leaderboard itself calls. Both need a
`Manifest`, and no function of this namespace returns one. To check and score your own
submission, use the command [`insbench suite check-submission`](cli.md#check-submission).

::: insbench.suite.read_submission

::: insbench.suite.score_submission

## Types in the signatures

These names can be imported from `insbench.suite`. They are not in `insbench.suite.__all__`, because
you meet them only as arguments, results and errors of the functions above.

::: insbench.suite.Submission

::: insbench.suite.SubmissionError

::: insbench.suite.Problem

::: insbench.suite.Manifest

::: insbench.suite.SuiteMismatch

::: insbench.suite.TruthTable

::: insbench.suite.TruthSource

::: insbench.suite.Rules

::: insbench.suite.CellScore
