# How to submit

A submission is data, never code: one directory of prediction files and a metadata file, added
to a fork of the repository and sent as a pull request against `main` (spec §14.7, D-166). The
pull request is scored by the leaderboard workflows and then closed, never merged; its files stay
retrievable at `refs/pull/<N>/head`. Everything in a submission is public and permanent
([Rules](rules.md#licence-publicity-conduct)).

!!! note "Practice round"
    The leaderboard scores the practice suite `suite-practice` now: follow the steps below with a model
    and an id of your own, and the bot scores your pull request. The suite has the cells and sizes of `suite-2027.1`, with one open and one
    hidden task per cell. Its key is public, so its hidden tasks are hidden in form only, and a practice
    result says little about a method. The files of `suite-2027.1` are published, but an entry for
    that suite is rejected until its leaderboard opens.

## What you need

- Python 3.11 or newer and Git.
- For the pull request, a GitHub account that is at least 30 days *(prov.)* old. A younger one has to
  wait until a maintainer adds a label. One account per team.
- 20 MB of disk for the tasks of the example. After the installation its commands took 8 seconds in all
  on a laptop.

Commands are for a terminal on Linux or macOS. On Windows the line that activates the environment is
`.venv\Scripts\activate`, and a command must stand on one line, without the `\` at the line ends.

## A complete example

The example enters one cell, `L0`, for the claim frequency. That is the smallest valid submission with
an open-task Score. All commands run in the root directory of your clone.

### 1. Fork, clone and install

[Fork the repository](https://github.com/sobsobsobsobsob/insbench/fork) on GitHub, without renaming it. Then:

```bash
git clone https://github.com/YOUR-LOGIN/insbench.git
cd insbench
python3 -m venv .venv
source .venv/bin/activate
pip install "insbench[baselines]"
```

The extra `baselines` installs the baseline models, which the example uses. On macOS, LightGBM needs
`brew install libomp`; the example works without it.

### 2. Get the files

A practice suite can be built on your computer. This writes the two tasks of the cell `L0` next to the
clone, not into it, so that they cannot get into the pull request:

```bash
insbench suite build --suite suite-practice --all --tasks L0-O01 L0-H01 \
    --key-file leaderboard/practice.key --out ../practice
```

```text
L0-O01 ok
L0-H01 ok
built 2 tasks (1 open, 1 hidden) in ../practice
```

Without `--tasks` you get all 12 tasks (312 MB, about a minute). The command refuses a directory
that holds files of the suite already. If your tasks are there, go on with step 3. To add other tasks,
pass `--overwrite`: tasks that you do not name stay as they are. [Suite](../suite.md#published-files)
lists the files of a task and what is in them.

You need not verify files that you built yourself. After a build with `--tasks`, `insbench suite verify`
compares them with the manifest in the package and can report `task.json: bytes` and `card.json: bytes`,
because these two files name the versions of insbench and numpy that wrote them. Name the tasks that you
built with `--tasks` there too; all others count as missing (`rows`).

### 3. Fit and predict

Save this as `../fit.py` and run `python ../fit.py`:

```python
from insbench.baselines import PoissonGLM
from insbench.suite import get_suite, load_part, write_predictions

files = "../practice"
entry = "leaderboard/submissions/my-first-entry"

for spec in get_suite("suite-practice").select(cell="L0"):
    train = load_part(files, spec.task, "train")
    test = load_part(files, spec.task, "test")
    model = PoissonGLM().fit(train)
    path = write_predictions(
        entry,
        spec,
        "frequency",
        policy_id=test.policy_id,
        prediction=model.predict(test),
    )
    print(path)
```

```text
leaderboard/submissions/my-first-entry/L0-O01.frequency.npy
leaderboard/submissions/my-first-entry/L0-H01.frequency.npy
```

**The example as it stands can be scored only once, for the first person who sends it.** It gives
everybody the same files, and files identical to those of a scored entry are rejected (E405); so is an
id that is taken (E404). `check-submission` cannot see either. Before you open a pull request, put your
own model in the place of `PoissonGLM`, and an id of your own in the place of `my-first-entry` in every
command. The [table](index.md) shows the ids of the scored entries; the id of a withdrawn entry is
taken too, but not shown.

For all cells build all 12 tasks in step 2 and write `select()` in the place of `select(cell="L0")`.

Your model gets the training part of the task: `train.X`,
`train.exposure`, `train.claim_count`, `train.claims` and `train.start_date`. It returns one number per
test policy: claims per year of exposure for `frequency`, the amount of one claim for `severity`, and
the amount per year of exposure for `pure_premium`.

**Without Python.** Read the files of the task with your own tool. Write one file
`<task>.<target>.csv` per task and target, with the columns `policy_id,prediction`, into a directory
that holds nothing else. Then:

```bash
insbench suite pack --suite suite-practice --from-csv ../csv \
    --out leaderboard/submissions/my-first-entry
```

### 4. Describe the entry

Read the [rules](rules.md#tracks-and-declarations) before this step: it states your track and what you
used, and it releases the files under CC0-1.0. The `--id` must be the name of the directory.

```bash
insbench suite finalize leaderboard/submissions/my-first-entry --suite suite-practice \
    --id my-first-entry --method "Poisson GLM" --author "Ada Example" --track blind \
    --declare uses_generator_code=false uses_other_worlds=false uses_open_truth=false \
    uses_external_data=false per_task_manual_tuning=false \
    --licence CC0-1.0
```

```text
wrote leaderboard/submissions/my-first-entry/submission.json: 2 prediction files
```

After every later change of a prediction file run it again. Then `--suite` and `--licence` are enough;
the rest is kept.

### 5. Check it

```bash
insbench suite check-submission leaderboard/submissions/my-first-entry --suite suite-practice \
    --score-open
```

```text
valid: 2 files, cells L0 frequency (hidden, open)
L0-O01 frequency: Score 0.9832
L0 frequency, open tasks: Score 0.9832, sd 0.0000, 1 worlds, 0 below the floor
```

The checks of the files are the same as those of the leaderboard, and the Scores of the open tasks are
the numbers that it will show. If something is wrong you get one line per problem, with a code
([Common problems](#common-problems)).

### 6. Open the pull request

Commits are public, with the name and the e-mail address that Git is set to. GitHub offers a private
address for this in your account settings, under "Emails".

```bash
git switch -c my-first-entry main
git add leaderboard/submissions/my-first-entry
git commit -m "Submission my-first-entry"
git diff --stat main...HEAD
git push -u origin my-first-entry
```

`git diff --stat main...HEAD` must list only files of your directory. Start every further entry from
`main` in the same way, with a new branch: one pull request is one entry. Then open a pull request on GitHub from this
branch against `main` of the original repository. Delete the text that GitHub puts into the
description: that checklist is for changes of the code. Do not open it as a draft, because drafts are
not scored.

## After the pull request is open

1. The workflow "Submission check" repeats step 5 and shows the result on its page. GitHub
   may wait for a maintainer to approve the run, also after a new push. You need do nothing.
2. A scoring run starts after each such check and also once a day. It scores your entry, unless a
   [quota](rules.md#accounts-and-quotas) makes your entry wait. Your place in the queue is the time of
   the first "Submission check" run of your current head commit, so every new commit takes a new place.
3. The bot writes a comment and closes the pull request. **Closed and not merged is the success.** The
   comment has the Scores of the hidden cells, a link to the record and a link to the
   [table](index.md).

If the entry is not valid, the pull request stays open and the comment lists the problems. Correct them
and push a new commit to the same branch. A submission that was scored cannot be changed: a new version
needs a new id and a new pull request.

## The same for `suite-2027.1`

When the leaderboard of `suite-2027.1` is open:

| | `suite-practice` | `suite-2027.1` |
| --- | --- | --- |
| Files | `insbench suite build`, as above | `insbench suite fetch --cells L0 --out ../suite-files` |
| Tasks per cell | 1 open, 1 hidden | 8 open, 12 hidden; the hidden ones are mandatory |
| `--suite` in the commands | always `--suite suite-practice` | leave it out |
| In the script | `get_suite("suite-practice")` | `get_suite()` |

The files of the practice round are also published as the
[release `suite-practice`](https://github.com/sobsobsobsobsob/insbench/releases/tag/suite-practice), so
you can download them instead of building them. Take the manifest of the release, because the one in the
package has other checksums:

```bash
curl -L -o ../practice-manifest.json \
    https://github.com/sobsobsobsobsob/insbench/releases/download/suite-practice/manifest.json
insbench suite fetch --suite suite-practice --manifest ../practice-manifest.json --out ../practice
```

## Common problems

| Message | Reason and remedy |
| --- | --- |
| `the practice key is refused for suite-2027.1`, E207 `this leaderboard scores suite-2027.1`, or E307 `1 of 12 are present` | You left out `--suite suite-practice`. |
| `policy_id has 160000 values, the test part … has 40000` | You predicted the training part. |
| `policy_id is not the set of test policies` | You predicted the test part of another task, or you left out `--suite suite-practice` (in Python: `suite="suite-practice"`). |
| E101 | `submission.json` is missing. Run `insbench suite finalize` (step 4) and add the file to the commit. |
| E102 `unexpected file` | The directory holds something else, for example `.DS_Store` of the macOS Finder. Delete it. |
| E208 | `--id` and the name of the directory differ. |
| E211, E304 | A prediction file changed after `finalize`. Run `finalize` again. |
| E307 | A cell lacks tasks. Predict every task of it, or remove the cell. |
| E308, E309 | Hidden tasks are missing. Open tasks alone are not a submission. |
| E401 | The commit has files outside your directory. |
| E402 | The branch holds more than one submission directory, for example because it was made from the branch of an earlier entry. Remove the other one: `git rm -r leaderboard/submissions/OTHER`, commit and push to the same branch. |
| E404 | The id is taken. Choose another one: `git mv leaderboard/submissions/OLD leaderboard/submissions/NEW`, run `finalize` again with `--id NEW`, then `git add leaderboard/submissions/NEW`, commit and push. With a plain `mv` the old directory stays in the pull request (E402). |
| E405 | Your files are identical to those of an entry that is already scored, your own entries included. If another account copied your files, open a dispute ([Rules](rules.md#accounts-and-quotas)). |
| `PoissonGLM` warns about columns without claims (`L3`, `L4`, `L4T`) | Not an error: rare postcodes and vehicle models have no claims in the training part. |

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
| Size | exactly 128 + 4 × `n_test` bytes (160,128 at 40,000) |
| Header | the first 128 bytes are exactly what `numpy.save` writes for such a vector |
| Rows | by position: row *k* is the policy of row *k* of the task's `test_policies.csv.gz` (ascending `policy_id`); there is no id column |
| Meaning | frequency: expected claims per year of exposure; severity: expected amount of one claim; pure premium: expected amount per year of exposure (the conventions of `Task.evaluate`, `Task.evaluate_severity` and `Task.evaluate_pure_premium`) |
| Values | finite; frequency from 10⁻⁹ to 10³, severity and pure premium from 10⁻⁶ to 10¹², limits included, compared on the stored float32 values |

`write_predictions` and `insbench suite pack` write this format and sort the rows by `policy_id`. The
most likely error is that ids and predictions do not belong together. Look at the Score of an open
task of `L0`. On that of `suite-practice` a `PoissonGLM` scores 0.98, and -1.06 with the rows in
reverse order. A low Score in `L3`, `L4` or `L4T` need not be such an error: the same model, with one
coefficient per postcode, scores 0.11, 0.04 and -0.11 on these open tasks.

## `submission.json`

`insbench suite finalize` writes this file; you need not write it by hand. It is one JSON object in
UTF-8 of at most 131,072 bytes; unknown keys are refused and every key is required.

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | int | `1` |
| `suite` | str | the suite that the leaderboard scores: `"suite-2027.1"`, or `"suite-practice"` in a practice round |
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
  suite cell, part and target (12 hidden or 8 open files; in a practice suite one file). A
  submission with an incomplete cell is rejected as a whole.
- At least one hidden cell is complete. No target and no suite cell is mandatory.
- An open cell is allowed only next to the complete hidden cell of the same suite cell and
  target; open cells add the open-task Scores and the column "open − hidden".

## Licence

By opening the pull request you release the prediction files and the metadata of
`submission.json` under CC0-1.0, the licence of the generated data, and state that you have
the right to do so. Code behind `code_url` keeps its own licence.
