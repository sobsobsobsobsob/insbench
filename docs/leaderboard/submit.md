# How to submit

A submission is data, never code: one directory of prediction files and a metadata file, added
to a fork of the repository and sent as a pull request against `main`. The
pull request is scored by the leaderboard workflows and then closed, never merged; its files stay
retrievable at `refs/pull/<N>/head`. Everything in a submission is public and permanent
([Rules](rules.md#licence-publicity-conduct)).

The leaderboard scores entries for [`suite-2027.1`](../suite.md).

## What you need

- Python 3.11 or newer and Git. `python3 --version` shows the version; the Python that comes with macOS
  is older.
- For the pull request, a GitHub account that is at least 30 days old. A younger one has to
  wait until a maintainer adds a label. One account per team.
- About 720 MB of disk: 340 MB for the tasks of the example, the rest for the clone and the Python
  packages. On a laptop the download of the tasks (165 MB) took 15 seconds, and the other commands
  after the installation took 23 seconds in all.

Commands are for a terminal on Linux or macOS. On Windows the line that activates the environment is
`.venv\Scripts\activate`, and a command must stand on one line, without the `\` at the line ends.

## A complete example

The example enters one cell, `L0`, for the claim frequency. It predicts the 20 tasks of this cell, 12
hidden and 8 open ones. The 12 hidden tasks alone are the smallest valid submission; the open tasks add
Scores that you can compute yourself. All commands run in the root directory of your clone.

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
`brew install libomp`; the example works without it. If `python3` is older than 3.11, write the name of a
newer one in the third line, for example `python3.12 -m venv .venv`.

### 2. Get the files

This downloads the tasks of the cell `L0` from the
[release `suite-2027.1`](https://github.com/sobsobsobsobsob/insbench/releases/tag/suite-2027.1). They
go next to the clone, not into it, so that they cannot get into the pull request:

```bash
insbench suite fetch --cells L0 --out ../suite-files
```

```text
suite-2027.1-L0-open.zip ok
suite-2027.1-L0-hidden.zip ok
fetched 2 archives (20 tasks) to ../suite-files
```

`fetch` checks every archive against the manifest in the package, so you need not verify the files
again. Without `--cells` you get all six cells: 2.9 GB to download, and twice that on disk. To add
other cells later, pass `--overwrite`: tasks that you do not name stay as they are.
[Suite](../suite.md#published-files) lists the files of a task and what is in them.

### 3. Fit and predict

Save this as `../fit.py` and run `python ../fit.py`:

```python
from insbench.baselines import PoissonGLM
from insbench.suite import get_suite, load_part, write_predictions

files = "../suite-files"
entry = "leaderboard/submissions/my-first-entry"

for spec in get_suite().select(cell="L0"):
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

It prints the 20 files that it writes:

```text
leaderboard/submissions/my-first-entry/L0-O01.frequency.npy
leaderboard/submissions/my-first-entry/L0-O02.frequency.npy
...
leaderboard/submissions/my-first-entry/L0-H12.frequency.npy
```

**Do not send the example as it stands.** The reference row `baseline-glm` is the same model, fitted to
the same training parts, so the example gives the same predictions. The leaderboard would score it
once, for the first person who sends it, with the badge "similar" and the note "20 of 20 files agree
with baseline-glm" ([Rules](rules.md#tracks-and-declarations)). It would also use one of that person's
[three scored submissions in 90 days](rules.md#accounts-and-quotas). After that it is rejected: an
entry with exactly the files of a scored entry gets E405, and an id that is taken gets E404.

`check-submission` cannot see any of this. Before you open a pull request, put your own model in the
place of `PoissonGLM`, and an id of your own in the place of `my-first-entry`: in the script (`entry`)
and in every command. A new id gives a new directory. Files that are in the directory already stay part
of the entry. The [table](index.md) shows the ids of the scored entries; the id of a withdrawn entry is
taken too, but not shown.

For other cells fetch their files in step 2, for example `--cells L0 L3`. `select` takes one cell, and
`select()` gives all of them. The target is the third argument of `write_predictions`. Two cells with
one target each:

```python
for cell, target in [("L0", "frequency"), ("L3", "severity")]:
    for spec in get_suite().select(cell=cell):
        ...
```

Your model gets the training part of the task: `train.X`,
`train.exposure`, `train.claim_count`, `train.start_date` and `train.claims`, one row per claim with
`policy_id`, `claim_id`, `amount` and `claim_date`. It returns one number per
test policy: claims per year of exposure for `frequency`, the amount of one claim for `severity`, and
the amount per year of exposure for `pure_premium`.

**Without Python.** Read the files of the task with your own tool. Write one file
`<task>.<target>.csv` per task and target, with the columns `policy_id,prediction`, into a directory
that holds nothing else. Then:

```bash
insbench suite pack --from-csv ../csv --out leaderboard/submissions/my-first-entry
```

### 4. Describe the entry

Read the [rules](rules.md#tracks-and-declarations) before this step: it states your track and what you
used, and it releases the files under CC0-1.0. The `--id` must be the name of the directory. What you
know from the pages [Home](../index.md), [Quickstart](../quickstart.md) and [Suite](../suite.md) does not
count as `uses_generator_code`; what you take from the specification or the source code does.

```bash
insbench suite finalize leaderboard/submissions/my-first-entry \
    --id my-first-entry --method "Poisson GLM" --author "Ada Example" --track blind \
    --declare uses_generator_code=false uses_other_worlds=false uses_open_truth=false \
    uses_external_data=false per_task_manual_tuning=false \
    --licence CC0-1.0
```

```text
wrote leaderboard/submissions/my-first-entry/submission.json: 20 prediction files
```

After every later change of a prediction file run it again. Then `--licence CC0-1.0` is enough; the
rest is kept. Further options are `--team`, `--description`, `--code-url`, `--paper-url`, a second
`--author` and `--derived-from` with the ids of entries that yours builds on
([Command line](../api/cli.md#finalize)).

### 5. Check it

```bash
insbench suite check-submission leaderboard/submissions/my-first-entry --score-open
```

```text
valid: 20 files, cells L0 frequency (hidden, open)
L0-O01 frequency: Score 0.9895
L0-O02 frequency: Score 0.9926
...
L0-O08 frequency: Score 0.9913
L0 frequency, open tasks: Score 0.9904, sd 0.0019, 8 worlds, 0 below the floor
```

The checks of the files are the same as those of the leaderboard, and the Scores of the open tasks are
the numbers that it will show. In the last line `sd` is the spread over the worlds, and a negative Score
counts as 0 ("below the floor"; [Rules](rules.md#aggregation-per-cell)). If something is wrong you get
one line per problem, with a code ([Common problems](#common-problems)).

### 6. Open the pull request

Commits are public for ever, with the name and the e-mail address that Git is set to. If nothing is set,
Git may use the names of your login and of your computer. GitHub offers a private address for this in your
account settings, under "Emails". Set both for this clone:

```bash
git config user.name "Ada Example"
git config user.email "ADDRESS"
```

```bash
git switch -c my-first-entry main
git add leaderboard/submissions/my-first-entry
git commit -m "Submission my-first-entry"
git --no-pager log -1 --format='%an <%ae>'
git --no-pager diff --stat main...HEAD
```

The last but one shows what will be public. The last must list only files of your directory; in the
example it ends with `21 files changed`.
Then push the branch:

```bash
git push -u origin my-first-entry
```

Open a pull request on GitHub from this branch against `main` of the original repository. Delete the
text that GitHub puts into the description: that checklist is for changes of the code. Do not open it
as a draft, because drafts are not scored. Start every further entry from `main` in the same way, with
a new branch: one pull request is one entry.

## After the pull request is open

1. The workflow "Submission check" repeats step 5 and shows the result on its page. GitHub
   may wait for a maintainer to approve the run, also after a new push. You need do nothing. There is no
   promised time for the approval.
2. A scoring run starts after each such check and also once a day. It scores your entry, unless a
   [quota](rules.md#accounts-and-quotas) makes your entry wait. The runs so far took 5 to 7 minutes on
   this suite, and longer when GitHub was short of machines. Your place in the queue is the time of
   the first "Submission check" run of your current head commit, so every new commit takes a new place.
   GitHub deletes that run after about 90 days; the [rules](rules.md#accounts-and-quotas) say which time
   counts then.
3. The bot closes the pull request before it scores the entry, and writes a comment afterwards.
   **Closed and not merged is the success.** The comment has the Scores of the hidden cells, a link to
   the record and a link to the [table](index.md).

**If the entry has to wait**, the comment says "This submission is queued; it is decided by a later run."
with a reason, E501 to E504 ([Common problems](#common-problems)). Do nothing: a later run takes the
entry by itself, and a new commit would lose its place. With E501 or E502 this holds however long the
entry waits. With E504 the pull request is closed after 30 days if nothing changes. GitHub deletes a
"Submission check" run after about 90 days: an entry that has had none of E501, E502 and E900 by then,
for example because the leaderboard was off, gets E504 and needs a new commit.

**If the entry is not valid**, the pull request stays open and the comment lists the problems. Correct them
and push a new commit to the same branch. After 30 days without a new commit the pull request is closed.

## Correct or withdraw a scored entry

A scored entry is never changed or deleted.

- **New predictions** are a new entry: a new id and a new pull request. It uses another of your three
  submissions in 90 days, and the old row stays in the table.
- **Only the name, a link, the track or a declaration is wrong**: do not send the same files again, they
  would be rejected (E405). Ask with the form
  ["Contact the maintainers"](https://github.com/sobsobsobsobsob/insbench/issues/new?template=contact.yml),
  from the account that opened the pull request. A maintainer can show the row in the other track, add a
  note to it, or hide a text or a link. They cannot replace a text.
- **Withdrawal**: ask with the same form. The row leaves the table; the files, the record and the pull
  request stay public, the id stays taken, and the submission still counts for the quotas
  ([Rules](rules.md#licence-publicity-conduct)).

## Try the steps with `suite-practice`

The practice suite `suite-practice` lets you try the steps on your own computer without the download. It
has the cells and sizes of `suite-2027.1`, with one open and one hidden task per cell. Its key is public,
so you build its files yourself. **The leaderboard does not score it**: an entry for it is rejected
(E207), also when "Submission check" finds it valid.

Install as in step 1. In the place of step 2 build the two tasks of the cell `L0` (18 MB, 5 seconds):

```bash
insbench suite build --suite suite-practice --all --tasks L0-O01 L0-H01 \
    --key-file leaderboard/practice.key --out ../practice
```

```text
L0-O01 ok
L0-H01 ok
built 2 tasks (1 open, 1 hidden) in ../practice
```

Without `--tasks` you get all 12 tasks (312 MB, about a minute).

In the script of step 3 change three lines. The entry goes next to the clone too:

```python
files = "../practice"
entry = "../practice-entry"

for spec in get_suite("suite-practice").select(cell="L0"):
```

Then finish and check the entry, with `--suite suite-practice` in every command:

```bash
insbench suite finalize ../practice-entry --suite suite-practice \
    --id practice-entry --method "Poisson GLM" --author "Ada Example" --track blind \
    --declare uses_generator_code=false uses_other_worlds=false uses_open_truth=false \
    uses_external_data=false per_task_manual_tuning=false \
    --licence CC0-1.0
insbench suite check-submission ../practice-entry --suite suite-practice --score-open
```

```text
wrote ../practice-entry/submission.json: 2 prediction files
valid: 2 files, cells L0 frequency (hidden, open)
L0-O01 frequency: Score 0.9832
L0 frequency, open tasks: Score 0.9832, sd 0.0000, 1 worlds, 0 below the floor
```

## Common problems

| Message | Reason and remedy |
| --- | --- |
| `No matching distribution found for insbench` | The Python of the environment is older than 3.11. Delete `.venv` and make it with a newer Python (step 1). |
| `../suite-files already holds …` | If it names archives such as `suite-2027.1-L0-open.zip`, you have these files: go on with step 3. If it names only `postcodes-2000.csv.gz`, `README.txt` and `manifest.json`, you are adding a cell: pass `--overwrite`. |
| `task L1-O01: task.json is missing in ../suite-files` | The script asks for a task that you did not fetch. Fetch its cell (step 2), or name only your cells in `select`. |
| `policy_id has 160000 values, the test part … has 40000` | You predicted the training part. |
| `policy_id is not the set of test policies` | You predicted the test part of another task, or of the same task of another suite. For files of `suite-practice` pass `--suite suite-practice` (in Python: `get_suite("suite-practice")`). |
| `predictions are outside [1e-9, 1e3]` | A predicted frequency is zero, negative or far too large ([Prediction files](#prediction-files)). |
| `cannot read leaderboard/submissions/…: not a directory` | The script wrote to another directory. Change the id in its line `entry` too. |
| `the practice key is refused for suite-2027.1` | You left out `--suite suite-practice`. The files of `suite-2027.1` are not built but fetched (step 2). |
| E101 | `submission.json` is missing. Run `insbench suite finalize` (step 4) and add the file to the commit. |
| E102 `unexpected file` | The directory holds something else, for example `.DS_Store` of the macOS Finder. Delete it. |
| E207 `suite is 'suite-practice', this leaderboard scores suite-2027.1` | The entry was made for the practice suite, which is not scored. To check it on your own computer pass `--suite suite-practice`. |
| E207 `suite is 'suite-2027.1', this leaderboard scores suite-practice` | A practice entry was finalized without `--suite suite-practice`. Run `finalize` again with it. |
| E208 | `--id` and the name of the directory differ. |
| E209 | The track `blind` needs `false` in the first three declarations. If one of them is `true`, pass `--track open`. |
| E211, E304 | A prediction file was added, removed or changed after `finalize`. Run `finalize` again. |
| E307 `11 of 12 are present` | A cell lacks tasks. Predict every task of it, or remove the cell. With `1 of 12` for a practice entry, `--suite suite-practice` is missing in the command. |
| E308, E309 | Hidden tasks are missing. Open tasks alone are not a submission. |
| E401 | The branch changes files outside your directory. Take them back: `git rm --cached FILE` for a file that you added, `git checkout main -- FILE` for one that you changed. Then commit and push. |
| E402 | The branch holds more than one submission directory, for example because it was made from the branch of an earlier entry. Remove the other one: `git rm -r leaderboard/submissions/OTHER`, commit and push to the same branch. |
| E404 | The id is taken. Choose another one: `git mv leaderboard/submissions/OLD leaderboard/submissions/NEW`, run `finalize` again with `--id NEW`, then `git add leaderboard/submissions/NEW`, commit and push. With a plain `mv` the old directory stays in the pull request (E402). |
| E405 | Your entry has exactly the files of an entry that is already scored, your own entries included. If another account copied your files, open a dispute ([Rules](rules.md#accounts-and-quotas)). |
| E501, E502 | Your account has 3 scored entries in 90 days, or 3 entries of all accounts were scored today (UTC). The entry waits and is scored later without a new commit. |
| E503 | 10 entries of your account were rejected in 7 days. The entry waits until fewer lie in the last 7 days. |
| E504 | "Submission check" has not run yet, or your account is younger than 30 days. The entry waits for a maintainer. If the check ran more than about 90 days ago, GitHub has deleted its run: push a new commit. |
| E900 | The scoring failed on our side. The entry stays in the queue and does not count. |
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
most likely error is that ids and predictions do not belong together. Look at the Scores of the open
tasks of `L0`. A `PoissonGLM` scores 0.99 on each of them, and between -1.02 and -0.93 with the rows in
reverse order. A low Score in `L3`, `L4` or `L4T` need not be such an error: the same model, with one
coefficient per vehicle model and postcode, has the mean Scores 0.15, 0.05 and 0.00 on their open
tasks, and on some tasks of `L4` and `L4T` it is below 0
([Baseline results](../results/suite-2027.1-open.md)).

## `submission.json`

`insbench suite finalize` writes this file; you need not write it by hand. It is one JSON object in
UTF-8 of at most 131,072 bytes; unknown keys are refused and every key is required.

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | int | `1` |
| `suite` | str | the suite that the leaderboard scores: `"suite-2027.1"` |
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
