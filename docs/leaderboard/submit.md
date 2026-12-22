# How to submit

A submission is data, never code: one directory of prediction files and a metadata file, added
to a fork of the repository and sent as a pull request against `main` (spec §14.7, D-166). The
pull request is scored by the leaderboard workflows and then closed, never merged; its files stay
retrievable at `refs/pull/<N>/head`. Everything in a submission is public and permanent
([Rules](rules.md#licence-publicity-conduct)).

!!! note "Not complete yet"
    The leaderboard is not switched on. The commands `insbench suite …` and the functions of
    `insbench.suite` that write and check a submission exist and are provisional; this page still
    lacks a worked example on the practice suite. The format below is fixed by the specification.

## Steps

1. Get the published files of the suite: the training part and the unlabelled test part of
   every task you predict ([Suite](../suite.md#published-files)).
2. For each task, fit a model on its training part and predict its test part, for one or more
   of the three targets.
3. Write one prediction file per task and target (`insbench.suite.write_predictions`, or
   `insbench suite pack` from CSV files), and the metadata file `submission.json`
   (`insbench suite finalize`).
4. Check the directory locally with `insbench suite check-submission --score-open`: the checks
   are the same as those the leaderboard runs, and the Scores of the open tasks are the numbers
   the leaderboard will show.
5. Open a pull request against `main` that adds only your directory. Your place in the queue is
   the time of the first "Submission check" run of its current head commit, so every new commit
   takes a new place ([Order of the queue](rules.md#accounts-and-quotas)).

## The directory

```text
leaderboard/submissions/<submission_id>/
    submission.json
    <task>.<target>.npy          one per (task, target) that is predicted
```

and nothing else: no subdirectory, every entry a regular file.

- `<submission_id>` has 3 to 40 characters, lower-case letters, digits and hyphens, starting
  with a letter or digit (`^[a-z0-9][a-z0-9-]{2,39}$`), and is unique within the suite.
- `<task>` is a task label of the suite, for example `L2-H07` or `L4T-O03`.
- `<target>` is `frequency`, `severity` or `pure_premium`.

## Prediction files

| Property | Rule |
| --- | --- |
| Container | NumPy `.npy` format 1.0 |
| Type and shape | little-endian float32 (`'<f4'`), C order, shape `(n_test,)`: 40,000 rows for every task of `suite-2027.1` |
| Size | exactly $128 + 4\,n_\text{test}$ bytes (160,128 at 40,000) |
| Header | the first 128 bytes are exactly what `numpy.save` writes for such a vector |
| Rows | by position: row $k$ is the policy of row $k$ of the task's `test_policies.csv.gz` (ascending `policy_id`); there is no id column |
| Meaning | frequency: expected claims per year of exposure; severity: expected amount of one claim; pure premium: expected amount per year of exposure (the conventions of `Task.evaluate`, `Task.evaluate_severity` and `Task.evaluate_pure_premium`) |
| Values | finite; frequency in $[10^{-9}, 10^{3}]$, severity and pure premium in $[10^{-6}, 10^{12}]$, compared on the stored float32 values |

A row-order mistake is the most likely error: it gives an open-task Score near or below 0.

## `submission.json`

One JSON object in UTF-8 of at most 131,072 bytes; unknown keys are refused and every key is
required.

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | int | `1` |
| `suite` | str | the suite of the leaderboard, `"suite-2027.1"` |
| `submission_id` | str | equals the directory name |
| `method` | str | 3 to 80 characters |
| `authors` | list of str | 1 to 20 names, each 1 to 80 characters |
| `team` | str or null | at most 80 characters; one GitHub account per team |
| `description` | str | at most 1,000 characters, plain text; `""` allowed |
| `code_url`, `paper_url` | str or null | an `https://` URL of at most 200 characters |
| `track` | str | `"blind"` or `"open"` ([Rules](rules.md#tracks-and-declarations)) |
| `declarations` | object | exactly the six keys of the rules page |
| `licence` | str | exactly `"CC0-1.0"` |
| `packed_with` | str | the insbench version that wrote the files; informational |
| `files` | object | file name → `{"sha256": <64 lower-case hex>, "n": <int>}`, one entry per `.npy` file |

Every string is in Unicode normal form NFC and contains no control or format character. No
e-mail address is collected; your GitHub login comes from the pull request. On the table,
`code_url` and `paper_url` become links only when their host is one of `arxiv.org`,
`codeberg.org`, `doi.org`, `github.com`, `gitlab.com`, `osf.io` and `zenodo.org` *(prov.)*;
any other URL is shown as text.

## Completeness

A *cell* of a submission is one suite cell, one target and one part (hidden or open);
`suite-2027.1` has 6 × 3 × 2 = 36 cells, 18 of them hidden.

- A cell is either absent or complete: every present cell holds the file of every task of its
  suite cell, part and target (12 hidden or 8 open files). A submission with an incomplete cell
  is rejected as a whole.
- At least one hidden cell is complete. No target and no suite cell is mandatory.
- An open cell is allowed only next to the complete hidden cell of the same suite cell and
  target; open cells add the open-task Scores and the column "open − hidden".

## Licence

By opening the pull request you release the prediction files and the metadata of
`submission.json` under CC0-1.0, the licence of the generated data, and state that you have
the right to do so. Code behind `code_url` keeps its own licence.

## Practice

The practice suites ([Suite](../suite.md#practice-suites)) are built from the public practice
key, so their hidden tasks are hidden in form only. `suite-practice` has the cells and sizes of
`suite-2027.1` with one open and one hidden task per cell; the practice round of the
leaderboard scores submissions to it, so a whole submission can be rehearsed without touching
the hidden worlds of `suite-2027.1`. `suite-tiny` has the same layout at 2,000 policies per
task, small enough for a first local trial.
