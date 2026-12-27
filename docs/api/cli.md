# Command line

The command `insbench`, also `python -m insbench`. Options are never abbreviated.

## `insbench generate`

Generates a task with `make_task` and writes its tables and its card to a directory.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out DIR` | output directory, created if missing | required |
| `--level L` | difficulty level | 0 |
| `--n-policies N` | number of policies | 100000 |
| `--dgp-seed D` | seed of the world | 0 |
| `--seed S` | seed of the sample | 0 |
| `--set KEY=VALUE ...` | override a knob; `VALUE` is parsed as JSON when possible and taken as a string otherwise; repeatable | none |
| `--format {csv,parquet}` | format of the tables; `parquet` needs the extra `parquet` | `csv` |
| `--overwrite` | replace the existing files in `DIR` | off |

Files: `policies.<ext>`, `claims.<ext>`, `truth.<ext>` and `card.json`; in addition
`policies_clean.<ext>` (the clean policies) when a defect knob (`missing_rate`, `error_rate`,
`duplicate_rate`, `exposure_error_rate`) is positive, and `postcodes.<ext>` (`postcode_table`)
when the knob `n_postcodes` is positive.

CSV conventions: UTF-8, `\n` line ends, the shortest float representation that reads back
exactly, dates `YYYY-MM-DD`, an empty field for a missing value. pandas reads the floats
exactly from pandas 3.1 on; before 3.1 pass `float_precision="round_trip"` to
`pandas.read_csv`.

```bash
insbench generate --out data --level 2 --dgp-seed 7 --seed 42 --set severity_family=lognormal --set tail_prob=0.05
```

## `insbench levels`

Prints every column of `list_levels()`, one block per level.

## Exit status

| Status | Meaning |
| --- | --- |
| 0 | success (also for `--help` and `--version`) |
| 1 | the output cannot be written (existing files without `--overwrite`, `DIR` is a file or cannot be created, a write error), memory runs out, or `--format parquet` lacks pyarrow |
| 2 | invalid arguments or knobs |
| 130 | interrupted |

Errors are reported as one line on standard error, without a traceback. A failed run leaves
`DIR` as it was.

## What is stable

The commands `generate` and `levels`, `--version`, `python -m insbench`, the options above and
their defaults, the exit status, the output file names, the column names and their order, the
CSV conventions and the column types of the Parquet files are stable
([Stability](../stability.md#command-line-and-files)). The text written to stdout, the help
text, the summary line and the bytes of a Parquet file are not.

## `insbench suite` (provisional)

The command group for the frozen [task suites](../suite.md). It is **provisional**: commands,
options and texts may change in a minor release, and every help text starts with
`Provisional (spec §14):` (spec §14.6.10, §14.7.6).

| Command | What it does | Who needs it |
| --- | --- | --- |
| [`list`](#list) | lists the suites, or the tasks of one | everybody |
| [`fetch`](#fetch) | downloads and extracts the published files | participants |
| [`verify`](#verify) | checks files, or the installed code, against a manifest | everybody |
| [`build`](#build) | writes the files of a suite | users of the practice suites; maintainers |
| [`pack`](#pack) | turns CSV predictions into prediction files | participants who do not use Python |
| [`finalize`](#finalize) | writes `submission.json` | participants |
| [`check-submission`](#check-submission) | checks a submission as the leaderboard does | participants |
| [`score`](#score) | scores a submission, hidden tasks included | maintainers |
| [`truth`](#truth) | writes the truth tables of test parts | maintainers |
| [`keygen`](#keygen) | creates the key of a suite | the owner of the suite |
| [`reveal`](#reveal) | reveals the task keys of a retired suite | maintainers |

The examples were run in the order of this page, most of them on `suite-tiny`, in a directory that
holds the public practice key as `practice.key`. The shown output is what they printed.

### Common rules

- **`--suite NAME`** names the suite. The default is `suite-2027.1`; `keygen` and `reveal` have no
  default. For a practice suite give it at every command.
- **The manifest** lists every file of a suite with its size, its SHA-256 and digests of its columns.
  The package contains one manifest per suite. Their status is `complete`: they list the open and the
  hidden tasks. A manifest of the open tasks alone has the status `open-only`.
- **Keys.** Only hidden tasks need a key. Give it as a file (`--key-file PATH`) or as the name of
  an environment variable (`--key-env NAME`), never the key itself: an argument with 32 or more
  hexadecimal characters in a row is refused without being repeated, unless it is the path of an
  existing file or a git commit after `--commit`, `--code-url` or `--paper-url`. The practice suites
  use the public key `leaderboard/practice.key` of the repository. It is refused for every other suite,
  and another key is refused for a practice suite.
- **No command prints a seed or a key.** When a key was read, a failure names the task and the kind
  of the error only.
- **A reader that goes away.** If standard output is closed early, as `| head -1` does, a command that
  has more to print ends with status 1. A command that writes files says `cannot write the output`.
  `build` and `fetch` leave the directory as it was if a progress line was lost, and `keygen` and
  `reveal` leave no file. Where only the last line of another command was lost, its files are complete.
- **Errors** are one line on standard error. A failed command leaves the output directory as it
  was; `truth` and `finalize` are the exceptions (see there).

| Exit status | Meaning |
| --- | --- |
| 0 | success |
| 1 | `verify` found a mismatch; a task, a download or a file operation failed; the output exists; the reader of the output went away (`verify DIR \| head -1`) |
| 2 | invalid arguments; an unknown suite, task or cell; an invalid submission; a missing or refused key; a refused request |
| 3 | `score` only: the scoring failed (E900) |
| 130 | interrupted |

### `list`

Prints one line per suite of the package, or with `--suite` one line per task.

| Option | Meaning | Default |
| --- | --- | --- |
| `--suite NAME` | list the tasks of this suite | list the suites |
| `--json` | print the same rows as JSON | off |

```bash
insbench suite list
```

```text
suite-2027.1: cells L0 L1 L2 L3 L4 L4T, 48 open and 72 hidden tasks, manifest complete
suite-practice: cells L0 L1 L2 L3 L4 L4T, 6 open and 6 hidden tasks, practice, manifest complete
suite-tiny: cells L0 L1 L2 L3 L4 L4T, 6 open and 6 hidden tasks, practice, manifest complete
```

### `build`

Generates tasks and writes their files: `DIR/<task>/<file>` for every task, the postcode table and
`README.txt`. `DIR/manifest.json` is written when all open tasks (`--open`) or all tasks (`--all`)
are built, and not with `--tasks` or for `--hidden` alone.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out DIR` | output directory, created if missing | required |
| `--suite NAME` | the suite | `suite-2027.1` |
| `--open`, `--hidden`, `--all` | the open tasks, the hidden tasks, both | `--open` |
| `--tasks LABEL ...` | only these tasks of the selection | all |
| `--key-file PATH`, `--key-env NAME` | the key; needed by `--hidden` and `--all` | none |
| `--archives` | also write one ZIP archive per cell and visibility; not with `--tasks` | off |
| `--manifest-only` | write `DIR/manifest.json` only; for the open tasks, without `--tasks` and `--archives` | off |
| `--base-url URL` | download address to record in the manifest | none |
| `--commit SHA` | git commit to record in the manifest | the variable `GITHUB_SHA` |
| `--lock PATH` | lock file whose SHA-256 is recorded in the manifest | none |
| `--overwrite` | replace existing files | off |
| `--quiet` | print the summary and the errors only | off |

```bash
insbench suite build --suite suite-tiny --all --archives --key-file practice.key --out tiny --quiet
insbench suite build --suite suite-tiny --all --tasks L2-O01 L2-H01 --key-file practice.key --out two
```

```text
built 12 tasks (6 open, 6 hidden) in tiny
L2-O01 ok
L2-H01 ok
built 2 tasks (1 open, 1 hidden) in two
```

**Refused** (status 2):

- a key for an open build, and `--hidden` or `--all` without one;
- a task that is not in the suite or not in the selection;
- files of a suite that is not a practice suite, by another insbench version than the one that its
  definition names. For `suite-2027.1` that is 1.0.0. `--manifest-only` is allowed;
- the hidden tasks of such a suite, once its manifest is complete.

For example, the release candidate 1.0.0rc1 does not write the files of `suite-2027.1`:

```bash
insbench suite build --out files
```

```text
insbench suite build: error: suite-2027.1 is built by insbench 1.0.0 only, running 1.0.0rc1 (see insbench suite build --help)
```

Files that exist in DIR are not replaced without `--overwrite` (status 1).

### `verify`

Checks a suite against its manifest. It writes nothing.

| Option | Meaning | Default |
| --- | --- | --- |
| `DIR` | directory of the suite, or one archive with `manifest.json` beside it | none |
| `--suite NAME` | the suite | `suite-2027.1` |
| `--files` | compare the size and the SHA-256 of every file in DIR | with DIR |
| `--regenerate` | generate the tasks in memory and compare their digests; reads no file | without DIR |
| `--full` | both, and compare every value in the files with the generated one | off |
| `--open`, `--hidden`, `--all` | the open tasks, the hidden tasks, both | `--all` |
| `--tasks LABEL ...` | only these tasks of the selection | all |
| `--manifest PATH` | compare with this manifest, a copy that you trust | see below |
| `--key-file PATH`, `--key-env NAME` | the key, to generate hidden tasks | none |
| `--quiet` | print the manifest line, the mismatches and the summary only | off |

The first line of the output names the manifest that was used: that of `--manifest`, else
`DIR/manifest.json`, else that of the package. A manifest found in DIR must agree with the package,
if the package has a complete one: the data of a suite never change, so a difference means that the
files are not those of the suite.

```bash
insbench suite verify tiny --suite suite-tiny --hidden
insbench suite verify tiny/suite-tiny-L2-open.zip --suite suite-tiny
insbench suite verify --suite suite-2027.1 --regenerate --open --tasks L0-O01
```

```text
manifest: tiny/manifest.json (complete)
L0-H01 ok
L1-H01 ok
L2-H01 ok
L3-H01 ok
L4-H01 ok
L4T-H01 ok
verified 6 tasks: 0 mismatches
manifest: tiny/manifest.json (complete)
L2-O01 ok
verified 1 tasks: 0 mismatches
manifest: packaged (complete)
L0-O01 ok
verified 1 tasks: 0 mismatches
```

A mismatch is one line: the file, the kind of the difference and, where there is one, the column.
Here one file is missing and one was changed:

```text
manifest: bad/manifest.json (complete)
L0-H01/train_claims.csv.gz: rows
L2-O01/test_policies.csv.gz: bytes
verified 12 tasks: 2 mismatches
```

| Kind | Meaning |
| --- | --- |
| `rows` | a file is missing or not in the manifest, or the number of rows or the column names differ |
| `bytes` | the size or the SHA-256 of a file or an archive differs |
| `exact` | integers, labels, dates or the structure of a JSON file differ |
| `float` | decimal numbers differ by more than the tolerance (1e-10 relative; with `--full`, numbers in the JSON files may also differ by 1e-12 absolute) |
| `descriptor` | the definition of the task does not lead to the recorded task |

- **Some cells only.** Tasks that you did not fetch or build count as missing files. Name the
  tasks that you have with `--tasks`, or verify the archives one by one.
- **`--manifest`** also compares sizes and SHA-256. Use it with the manifest of the same release:
  files that another machine or another insbench version wrote can hold the same data in other
  bytes.

**Refused** (status 2): `--files` or `--full` without DIR; a manifest of another suite (`the suite
name differs`: give `--suite`); a manifest without file sizes, such as `build --manifest-only` writes,
in the modes that read files; and generating hidden tasks without the key. `--full` without a key
checks the hidden tasks by their files only, and says so; with `--hidden`, or with a hidden task in
`--tasks`, it is refused.

### `fetch`

Downloads the archives of a suite, the postcode table and `README.txt`, checks the size and the
SHA-256 of each against the manifest, and extracts the archives into DIR. The archives stay in DIR,
and the manifest that was used is written to `DIR/manifest.json`.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out DIR` | output directory, created if missing | required |
| `--suite NAME` | the suite | `suite-2027.1` |
| `--cells CELL ...` | only these cells | all |
| `--open`, `--hidden`, `--all` | the open tasks, the hidden tasks, both | `--all` |
| `--base-url URL` | an `https` or `file` address of the directory with the files | that of the manifest |
| `--manifest PATH` | use this manifest | that of the package |
| `--overwrite` | replace existing files | off |

```bash
insbench suite fetch --suite suite-tiny --cells L0 L2 --hidden --base-url "file://$PWD/tiny" \
    --manifest tiny/manifest.json --out part
```

```text
suite-tiny-L0-hidden.zip ok
suite-tiny-L2-hidden.zip ok
fetched 2 archives (2 tasks) to part
```

**Refused** (status 2): a suite without published files, an unknown cell, and a suite whose manifest
records no address, unless you give `--base-url`. The last is the answer for the practice suites:

```text
insbench suite fetch: error: the manifest of suite-tiny (status complete) records no base URL: pass --base-url (see insbench suite fetch --help)
```

A failed download, a file with another size or SHA-256 and files that exist in DIR without
`--overwrite` give status 1. A second `fetch` into the same DIR, also of other cells, needs
`--overwrite` because of the three files that every fetch writes; the tasks that it does not name
stay. A practice suite can be built by every version of insbench, and
`task.json` and `card.json` name the version. So a release that another version built never has the
SHA-256 values of the manifest in the package, and `fetch` stops with `<archive>: bytes`. Download the
`manifest.json` of that release first and pass it with `--manifest`.

### `pack`

Reads `CSVDIR/<task>.<target>.csv` or `.csv.gz` with exactly the columns `policy_id,prediction` and
writes `SUBDIR/<task>.<target>.npy`, the format of the leaderboard. The rows may have any order. It
writes every file or none, and never `submission.json`. A prediction file that exists in SUBDIR is
replaced without a question; run `finalize` again after that.

| Option | Meaning | Default |
| --- | --- | --- |
| `--from-csv CSVDIR` | directory with the CSV files and nothing else | required |
| `--out SUBDIR` | the submission directory, created if missing | required |
| `--suite NAME` | the suite | `suite-2027.1` |
| `--suite-dir DIR` | directory of a fetched suite; its `manifest.json` is used | the manifest of the package |

In the example the directory `csv` holds a prediction of 0.1 for every test policy of `L0-O01` and
`L0-H01`. This Python script made it from the files in `tiny`:

```python
from pathlib import Path

import pandas as pd

Path("csv").mkdir()
for task in ["L0-O01", "L0-H01"]:
    test = pd.read_csv(f"tiny/{task}/test_policies.csv.gz")
    table = pd.DataFrame({"policy_id": test["policy_id"], "prediction": 0.1})
    table.to_csv(f"csv/{task}.frequency.csv", index=False)
```

```bash
head -n 3 csv/L0-H01.frequency.csv
insbench suite pack --from-csv csv --out constant --suite suite-tiny
```

```text
policy_id,prediction
16,0.1
19,0.1
wrote 2 prediction files to constant; next: insbench suite finalize
```

**Refused** (status 2): a file with another name, other columns, policy ids that are not exactly those
of the test part, and predictions that are not finite or outside the
[allowed range](../leaderboard/submit.md#prediction-files).

### `finalize`

Writes `SUBDIR/submission.json` with the metadata of the entry and the SHA-256 of every prediction
file, then checks the submission. Run it again after every change of a file.

| Option | Meaning | Default |
| --- | --- | --- |
| `SUBDIR` | the submission directory | required |
| `--licence CC0-1.0` | releases the files under CC0-1.0; needed at every call | required |
| `--id ID` | the submission id, equal to the name of SUBDIR | first call: required |
| `--method TEXT` | name of the method, 3 to 80 characters | first call: required |
| `--author NAME` | an author; repeat the option for each | first call: required |
| `--track blind` or `open` | the [track](../leaderboard/rules.md#tracks-and-declarations) | first call: required |
| `--declare KEY=BOOL ...` | `true` or `false` for each of `uses_generator_code`, `uses_other_worlds`, `uses_open_truth`, `uses_external_data`, `per_task_manual_tuning` | first call: all five required |
| `--derived-from ID ...` | the submissions that this one builds on; no ID means none | none |
| `--team`, `--description`, `--code-url`, `--paper-url` | optional texts; `''` removes one | empty |
| `--suite NAME`, `--suite-dir DIR` | as for `pack` | |

A later call keeps what you do not give.

```bash
insbench suite finalize constant --suite suite-tiny --licence CC0-1.0 --id constant \
    --method "Constant frequency" --author "Ada Example" --track blind \
    --declare uses_generator_code=false uses_other_worlds=false uses_open_truth=false \
              uses_external_data=false per_task_manual_tuning=false
insbench suite finalize constant --suite suite-tiny --licence CC0-1.0 --description "0.1 for everybody"
```

```text
wrote constant/submission.json: 2 prediction files
wrote constant/submission.json: 2 prediction files
```

If the submission is not valid, the file is written all the same, the problems are printed and the
status is 2:

```text
insbench suite finalize: wrote constant/submission.json, but the submission is not valid yet:
E208 submission.json: submission_id 'another-name' differs from the directory name 'constant'
```

### `check-submission`

Applies the format checks of the leaderboard to a submission directory. It writes nothing. What only
GitHub knows, such as quotas and a submission id that is taken, is not checked.

| Option | Meaning | Default |
| --- | --- | --- |
| `SUBDIR` | the submission directory | required |
| `--score-open` | also generate the open tasks that are predicted and print their Scores | off |
| `--json` | print one JSON object with `valid`, `problems` and `open` | off |
| `--suite NAME`, `--suite-dir DIR` | as for `pack` | |

```bash
insbench suite check-submission constant --suite suite-tiny --score-open
insbench suite check-submission constant --suite suite-practice
```

The second command names the wrong suite and ends with status 2:

```text
valid: 2 files, cells L0 frequency (hidden, open)
L0-O01 frequency: Score -0.0008
L0 frequency, open tasks: Score 0.0000, sd 0.0000, 1 worlds, 1 below the floor
E205 submission.json: 'files.L0-H01.frequency.npy.n' must be the number of test policies of the task
E205 submission.json: 'files.L0-O01.frequency.npy.n' must be the number of test policies of the task
E207 submission.json: suite is 'suite-tiny', this leaderboard scores suite-practice
E302 'L0-H01.frequency.npy': 1728 bytes, expected 160128 (128-byte header and 4 bytes for each of 40000 test policies)
E302 'L0-O01.frequency.npy': 1728 bytes, expected 160128 (128-byte header and 4 bytes for each of 40000 test policies)
```

Spec §14.7.4 lists every code. With an `open-only` manifest `pack`, `finalize`, `check-submission` and
`score` refuse the suite with status 2, because every submission predicts hidden tasks.

### `score`

Scores a submission and writes the Scores to a new JSON file, rounded as on the leaderboard. A hidden
cell gets its mean over worlds and never a Score per world. This is a command for maintainers; on a
practice suite everybody can use it, because the key is public.

| Option | Meaning | Default |
| --- | --- | --- |
| `SUBDIR` | the submission directory | required |
| `--out FILE` | the file to create; an existing one is never replaced (status 1) | required |
| `--part open`, `hidden` or `both` | the tasks to score; `open` needs no key | `both` |
| `--key-file PATH`, `--key-env NAME` | the key | none |
| `--suite NAME`, `--suite-dir DIR` | as for `pack` | |

```bash
insbench suite score constant --suite suite-tiny --key-file practice.key --out scores.json
```

```text
wrote scores.json
```

The part `hidden` of `scores.json`:

```json
"hidden": {
 "frequency": {
  "L0": {
   "mean": 0.0,
   "n_floored": 1,
   "n_worlds": 1,
   "sd": 0.0
  }
 }
}
```

An invalid submission, a missing key and, for hidden tasks of a suite that is not a practice suite,
another insbench version than that of the suite are refused (status 2). Once the scoring has started,
a failure prints one fixed line and gives status 3:

```text
E900 internal scoring error in run local; nothing was scored and no quota was used. The maintainers see this run
```

### `truth`

Generates tasks, compares their published part with the manifest and writes `DIR/<task>.truth.npz`
for each task that agrees: policy ids, clean exposure and the true frequency, severity and pure premium
of the test part. The files can be read by their owner only (mode 0600).

| Option | Meaning | Default |
| --- | --- | --- |
| `--out DIR` | output directory, created with mode 0700 | required |
| `--suite NAME` | the suite | `suite-2027.1` |
| `--tasks LABEL ...` | only these tasks | every task of the manifest |
| `--manifest PATH` | compare with this manifest | that of the package |
| `--key-file PATH`, `--key-env NAME` | the key, for hidden tasks | none |
| `--overwrite` | replace existing files | off |
| `--quiet` | print the summary and the errors only | off |

```bash
insbench suite truth --suite suite-tiny --tasks L2-O01 L2-H01 --key-file practice.key --out truth
```

```text
L2-O01 ok
L2-H01 ok
wrote 2 truth tables to truth
```

A task that does not agree with the manifest gets no file, the others are still written, and the
status is 1. **Refused** (status 2): hidden tasks without the key; a DIR that holds, or lies below,
published files of a suite, so that no truth gets into a release; and, for hidden tasks of a suite
that is not a practice suite, another insbench version than that of the suite.

### `keygen`

Creates a new random key for a suite in a new file with mode 0600 and prints its commitment, a
hash value that identifies the key and does not reveal it. It prints nothing else.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out PATH` | the file to create; an existing one is never replaced (status 1) | required |
| `--suite NAME` | the suite | required |

Only the owner of a suite runs this command, once, in a terminal of their own
([Release runbook](../release.md#step-17-create-the-key)). It is refused for the practice suites
(status 2):

```text
insbench suite keygen: error: practice suites use the public practice key (see insbench suite keygen --help)
```

### `reveal`

Writes the task keys of hidden tasks to a new JSON file with mode 0600. Whoever has this file can
compute the truth of these tasks, so the command is only for a suite that is retired. The key of the
suite itself is not written.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out PATH` | the file to create; an existing one is never replaced (status 1) | required |
| `--suite NAME` | the suite | required |
| `--confirm NAME` | the name of the suite again | required |
| `--tasks LABEL ...` or `--all-hidden` | the hidden tasks to reveal | one is required |
| `--key-file PATH`, `--key-env NAME` | the key | one is required |
| `--manifest PATH` | compare with this manifest | that of the package |

```bash
insbench suite reveal --suite suite-tiny --confirm suite-tiny --tasks L2-H01 --key-file practice.key --out revealed.json
```

```text
wrote revealed.json: 1 task keys
```

**Refused** (status 2): another name after `--confirm`, an open task, and a suite whose manifest does
not list hidden tasks.
