# The task suite

A *suite* is a frozen list of tasks. Everybody who uses it fits on the same data and is scored
in the same way, so results can be compared (spec §14.4, D-158).

- A *cell* is one combination of level preset, cell overrides and split kind.
- A *task* is one world of a cell: one `dgp_seed`, one sample seed and one split of one size.
- An *open* task publishes its seeds, its truth and its test labels. Use it to develop and to
  check a method.
- A *hidden* task publishes only the training part and the test part without labels. Its seeds
  are derived from a secret master key and are never published (spec §14.5). The leaderboard
  scores the predictions for it.

!!! note "What exists today"
    The package contains the definition of `suite-2027.1` and the digests of its 48 open tasks.
    You can [use the open tasks from the package](#read-an-open-task-from-the-package) now.
    **The release with the files does not exist yet**: nobody has built the 72 hidden tasks,
    there is nothing to download, and the leaderboard of this suite is not open. The hidden tasks are
    to come with insbench 1.0.0. Until then the [practice suites](#practice-suites) have hidden tasks
    that you can build yourself, and a practice round of the leaderboard scores `suite-practice`
    ([how to submit](leaderboard/submit.md)).

## `suite-2027.1`

Every cell has 200,000 policies, the test share `"0.2"` (a test part of 40,000 policies and a
training part of 160,000) and the three targets: claim frequency, severity and pure premium.

| Cell | Level | Split | Open tasks | Hidden tasks |
| --- | --- | --- | --- | --- |
| `L0` | 0 | random | 8 | 12 |
| `L1` | 1 | random | 8 | 12 |
| `L2` | 2 | random | 8 | 12 |
| `L3` | 3 | random | 8 | 12 |
| `L4` | 4 | random | 8 | 12 |
| `L4T` | 4 | out of time | 8 | 12 |

That is 120 tasks: 48 open and 72 hidden. The knobs are identical within a cell: they are those
of its level preset, without overrides.

- **One task is one world, one sample and one split.** No `dgp_seed` and no sample seed occurs
  in two tasks of a suite. `L4` and `L4T` are different worlds, not two splits of one task.
- **Level 4.** The training part also holds the duplicate records of its policies: 1,505 to
  1,635 in the 16 open tasks. The test part holds originals only.

### Task labels

A task is labelled `<cell>-<O|H><ww>`: the cell, `O` for open or `H` for hidden, and the world
number with two digits, `01`–`08` for open and `01`–`12` for hidden tasks; for example
`L2-O03` or `L4T-H11`.

`get_suite` returns the definition from the installed package:

```pycon
>>> from insbench.suite import get_suite
>>> suite = get_suite("suite-2027.1")
>>> suite.n_policies, len(suite.tasks), suite.cells
(200000, 120, ('L0', 'L1', 'L2', 'L3', 'L4', 'L4T'))
>>> [spec.task for spec in suite.select(cell="L2", visibility="open")]
['L2-O01', 'L2-O02', 'L2-O03', 'L2-O04', 'L2-O05', 'L2-O06', 'L2-O07', 'L2-O08']
>>> spec = suite.task("L4T-O02")
>>> spec.level, spec.split_kind, spec.test_size, spec.dgp_seed, spec.seed
(4, 'out_of_time', '0.2', 27105002, 27105502)
```

### Open tasks

With the cell index `c` (0 for `L0` to 5 for `L4T`) and the world number `w` (1 to 8):

```text
dgp_seed = 27100000 + 1000 * c + w
seed     = dgp_seed + 500
```

| Cell | `dgp_seed` | `seed` |
| --- | --- | --- |
| `L0` | 27100001 – 27100008 | 27100501 – 27100508 |
| `L1` | 27101001 – 27101008 | 27101501 – 27101508 |
| `L2` | 27102001 – 27102008 | 27102501 – 27102508 |
| `L3` | 27103001 – 27103008 | 27103501 – 27103508 |
| `L4` | 27104001 – 27104008 | 27104501 – 27104508 |
| `L4T` | 27105001 – 27105008 | 27105501 – 27105508 |

An open task is one public call, for example

```python
make_task(2, n_policies=200_000, dgp_seed=27102003, seed=27102503).split("random", 0.2)
```

All 48 open worlds could be built at the first attempt, so no task has a replacement seed.

### Hidden tasks

The `dgp_seed` and the sample seed of a hidden task are 128-bit values derived from the master
key; its sample streams are keyed, its policies are relabelled by a secret permutation, and the
claims are renumbered (spec §14.5, D-159, D-160). The test part of a hidden task has no claim
counts and no claims.

## Read an open task from the package

`open_task` makes an open task with its published seeds. It needs no download and no key. The
result is an ordinary [`Task`](api/insbench.md) with truth, ceilings and evaluation. A task of
200,000 policies takes between 0.2 s (`L0-O01`) and 1.7 s (`L4-O01`) on a laptop. The example uses
`suite-tiny`, which has 2,000 policies per task; without the argument `suite` you get
`suite-2027.1`.

```pycon
>>> from insbench.baselines import Null
>>> from insbench.suite import open_task
>>> spec = get_suite("suite-tiny").task("L0-O01")
>>> task = open_task(spec.task, suite=spec.suite)
>>> train, test = task.split(spec.split_kind, float(spec.test_size))
>>> len(train), len(test)
(1600, 400)
>>> report = task.evaluate(Null().fit(train).predict(test), on=test)
>>> abs(report.score) < 0.05
True
```

Take the split from the definition, as here: the cell `L4T` is split out of time. A hidden task
has no public seeds, so it cannot be made this way:

```pycon
>>> open_task("L2-H03")
Traceback (most recent call last):
    ...
ValueError: task L2-H03 is hidden: its seeds are not published
```

To check that your installation generates the open tasks exactly as the suite records them:

```bash
insbench suite verify --suite suite-2027.1 --regenerate --open
```

This compares every column of the 48 tasks with the digests in the package. It took 68 s and
0.89 GB of memory on a 10-core laptop. Add `--tasks L0-O01` to check one task only.

## Published files

Each task is a directory of gzip-compressed CSV files (spec §14.6.1):

| File | Open | Hidden | Contents |
| --- | --- | --- | --- |
| `task.json` | yes | yes | the knobs, the column types and categories, and statistics of the published training file |
| `train_policies.csv.gz` | yes | yes | `policy_id`, the features, `exposure` (recorded), `claim_count`, `start_date` |
| `train_claims.csv.gz` | yes | yes | `policy_id`, `claim_id`, `amount`, `claim_date` |
| `test_policies.csv.gz` | yes | yes | `policy_id`, the features, `exposure` (recorded), `start_date`; never a claim field |
| `test_labels.csv.gz` | yes | never | `policy_id`, `claim_count` |
| `test_claims.csv.gz` | yes | never | as `train_claims` |
| `truth.csv.gz` | yes | never | `policy_id`, `part`, `exposure` (clean), `lambda_true`, `mu_true`, `pp_true` |
| `clean_policies.csv.gz` | `L4`, `L4T` | never | the policies without data defects |
| `card.json` | yes | never | the world card |

`test_policies` has the same columns in open and hidden tasks, so one pipeline serves both. Next to
the task directories a suite has three files: `manifest.json` (every file with its size, SHA-256
and digests), `postcodes-2000.csv.gz` (`postcode_table(2000)`, for the levels with postcodes) and
`README.txt` (the layout and the reading rules).

The files are packed as one ZIP archive per cell and visibility, for example
`suite-2027.1-L4T-hidden.zip`. The archives, the manifest, the postcode table and the README will
be the assets of the GitHub release `suite-2027.1`, which the owner publishes. The hidden archives
will exist only there. The open files can also be written by insbench 1.0.0 itself
(`insbench suite build`); every other version refuses to write them. Suite files are never
committed to the repository.

### Sizes

The release does not exist yet, so these are not download sizes read from it. The open archives
were measured on the 48 open tasks (2026-12-22, macOS, zlib 1.2.12); another zlib gives slightly
other sizes. The hidden archives *(prov.)* are 12 times the size of one hidden task of
`suite-practice`. 1 MB is one million bytes.

| Cell | Open archive (8 tasks) | One open task | Hidden archive (12 tasks) |
| --- | --- | --- | --- |
| `L0` | 99.6 MB | 12.4 MB | 66 MB *(prov.)* |
| `L1` | 99.5 MB | 12.4 MB | 66 MB *(prov.)* |
| `L2` | 253.8 MB | 31.7 MB | 297 MB *(prov.)* |
| `L3` | 264.7 MB | 33.1 MB | 310 MB *(prov.)* |
| `L4` | 453.3 MB | 56.7 MB | 286 MB *(prov.)* |
| `L4T` | 453.1 MB | 56.6 MB | 285 MB *(prov.)* |
| all | 1.62 GB | | 1.31 GB *(prov.)* |

### Download and verify

Once the release exists, these commands of insbench 1.0.0 fetch the files and check them:

```bash
insbench suite fetch --hidden --out suite-files              # the hidden tasks of every cell
insbench suite fetch --hidden --cells L0 L2 --out two-cells  # or of two cells
insbench suite verify suite-files --hidden
```

`fetch` checks the size and the SHA-256 of every archive against the manifest in the package,
extracts it and keeps it, so DIR needs twice the size of the archives. `--open` fetches the open
tasks, and without `--open` and `--hidden` you get both. `verify` reads the files again and names
each file that is missing or changed. If you fetched some cells only, name their tasks with
`--tasks`, or verify the archives one by one: `insbench suite verify DIR/ARCHIVE.zip`. Files that
you did not fetch are reported as missing otherwise.

Today `fetch` answers

```text
insbench suite fetch: error: suite-2027.1 has no published files yet (status open-only) (see insbench suite fetch --help)
```

[The command line](api/cli.md#insbench-suite-provisional) describes every command and option.

### Read the files

`insbench.suite.load_part(root, task, part)` reads the part `"train"` or `"test"` of a task as a
`Dataset`, with the types and categories of `task.json`. `root` is the directory or one archive.
For an open task the result equals the part that `open_task` gives.

With another tool, read the floats with a correctly rounding parser, for example
`pandas.read_csv` from pandas 3.1 on, or `pandas.read_csv(..., float_precision="round_trip")`
before. An empty field is a missing value. The column types, the categories and their order are in `task.json`.

## From the data to a submission file

This example builds one open and one hidden task of `suite-tiny`, reads them, predicts and writes
a valid submission. It is one Python session. `run` calls the command line in a temporary
directory; you can type the same commands in a terminal.

```pycon
>>> import subprocess, sys, tempfile
>>> from pathlib import Path
>>> work = Path(tempfile.mkdtemp())
>>> def run(command):
...     words = [sys.executable, "-m", *command.split()]
...     done = subprocess.run(words, cwd=work, capture_output=True, text=True, check=True)
...     print(done.stdout, end="")
```

**1. Get the files.** Hidden tasks need the key of the suite. For the practice suites it is public:
the bytes 0 to 31, which is also the content of the file `leaderboard/practice.key` of the
repository.

```pycon
>>> _ = (work / "practice.key").write_text(bytes(range(32)).hex())
>>> tasks = "--suite suite-tiny --all --tasks L0-O01 L0-H01"
>>> run(f"insbench suite build {tasks} --key-file practice.key --out files")
L0-O01 ok
L0-H01 ok
built 2 tasks (1 open, 1 hidden) in files
```

**2. Read them.** The hidden test part has the features, the exposure and the start dates. It has
no claims.

```pycon
>>> from insbench.suite import load_part
>>> train = load_part(work / "files", "L0-H01", "train")
>>> test = load_part(work / "files", "L0-H01", "test")
>>> len(train), int(train.claim_count.sum()), len(train.claims)
(1600, 114, 114)
>>> len(test), test.claim_count is None, test.claims is None
(400, True, True)
```

The open task on disk is the open task of the package:

```pycon
>>> load_part(work / "files", "L0-O01", "test") == task.split("random", 0.2)[1]
True
```

**3. Fit and predict.** Fit one model per task, on the training part of that task. Any model will
do; `Null` stands for yours. A frequency is a number of claims per year of exposure.
`write_predictions` puts the rows in the order of the format by `policy_id` and refuses ids that are
not those of the test part.

```pycon
>>> from insbench.suite import write_predictions
>>> entry = work / "my-first-entry"
>>> for label in ["L0-O01", "L0-H01"]:
...     train = load_part(work / "files", label, "train")
...     test = load_part(work / "files", label, "test")
...     model = Null().fit(train)
...     path = write_predictions(
...         entry,
...         label,
...         "frequency",
...         suite="suite-tiny",
...         policy_id=test.policy_id,
...         prediction=model.predict(test),
...     )
...     print(path.name, path.stat().st_size, "bytes")
L0-O01.frequency.npy 1728 bytes
L0-H01.frequency.npy 1728 bytes
```

**4. Describe the entry.** `finalize_submission` writes `submission.json` and checks the whole
directory. The directory must have the name of the submission. The
[rules](leaderboard/rules.md#tracks-and-declarations) explain the track and the declarations.

```pycon
>>> from insbench.suite import finalize_submission
>>> path = finalize_submission(
...     entry,
...     suite="suite-tiny",
...     submission_id="my-first-entry",
...     method="Constant frequency",
...     authors=["Ada Example"],
...     track="blind",
...     declarations=dict(
...         uses_generator_code=False,
...         uses_other_worlds=False,
...         uses_open_truth=False,
...         uses_external_data=False,
...         per_task_manual_tuning=False,
...         derived_from=[],
...     ),
...     licence="CC0-1.0",
... )
>>> sorted(file.name for file in entry.iterdir())
['L0-H01.frequency.npy', 'L0-O01.frequency.npy', 'submission.json']
```

**5. Check it as the leaderboard does.** `--score-open` also scores the open tasks. A constant
prediction has a Score near 0.

```pycon
>>> run("insbench suite check-submission my-first-entry --suite suite-tiny --score-open")
valid: 2 files, cells L0 frequency (hidden, open)
L0-O01 frequency: Score -0.0...
L0 frequency, open tasks: Score 0.0000, sd 0.0000, 1 worlds, 1 below the floor
>>> import shutil
>>> shutil.rmtree(work)
```

An entry for `suite-2027.1` is made in the same way, once its files are published: get them with
`fetch`, write `suite-2027.1` in the place of `suite-tiny`, and predict all 12 hidden tasks of a cell
(and all 8 open ones, if you want their Scores). [How to submit](leaderboard/submit.md) goes on
from here.

## What a hidden task shows and hides

| | Open task | Hidden task |
| --- | --- | --- |
| level, knobs, split, column types | shown | shown |
| training part: features, recorded exposure, start dates, claim counts, claims | shown | shown |
| test part: features, recorded exposure, start dates | shown | shown |
| test part: claim counts and claims | shown | never published |
| `dgp_seed` and sample seed | shown | never published |
| true frequency, severity and pure premium | `truth.csv.gz` | never published |
| clean values behind the data defects (level 4) | `clean_policies.csv.gz` | never published |
| world card | `card.json` | never published |
| policy ids and claim ids | those of the generator | new numbers; the old ones are never published |

Of the test part of a hidden task, only the features, the recorded exposure and the start date
are published (D-161, the owner's decision O5). The statistics in its `task.json` come from the
published files alone.

### What hidden seeds do not hide

**Hidden seeds hide the world, not the family of worlds it is drawn from** (D-217). The generator is
public. Anyone can read which effects a level has, their shapes and the distributions they are drawn
from, and can build any number of other worlds of the same level. A method that uses this can
predict a part of the truth of a hidden task without its claims. This was measured:

- A prediction from the generator code sees the features of the task but none of its claims; only its
  total is set to the true one. Its mean Score is 0.92 at level 0, 0.95 at level 1 and 0.64 at level 4
  (registered test W3 on 1,000 worlds per level, D-228). The best fitted baseline of the package has
  0.99, 0.98 and 0.66 there (20 tuning worlds).
- A model that learned its pair effects from 80 other worlds has a higher mean Score than every
  baseline of the package at level 2: 0.91 against 0.89 (20 tuning worlds, D-229).

No technical measure prevents this. The leaderboard asks entries to declare it, and marks a cell
where it matters as `family-informative`. All six cells of `suite-2027.1` carry this mark (D-234). [Limitations](limitations.md#the-family-of-worlds-is-public)
has the numbers and their limits.

### What the published files reveal

By the analysis in spec §14.5.8, an attacker with the source code, every published file of the suite,
the manifest and unlimited computation short of breaking HMAC-SHA-256 cannot derive the key, the
seeds, the test claims or the truth of a hidden task. This is about exact values; the paragraphs
above say what can be predicted. Three residuals remain:

1. **Ties on the boundary start day of the out-of-time split (`L4T`).** Among the *m* policies
   of the boundary day, *k* of them in the test part, the test-side ones have the smaller
   generator ids (`lexsort((policy_id, -start_day))`, §12.9): at most
   log₂ C(*m*, *k*) bits of generator order; *m* ≈ *n*/1826 ≈ 110 at 200 000
   policies; 3.8 bits in a design probe (*n* = 20 000, *m* = 14, *k* = 13). The generator
   order serves only attacks on consecutive outputs, which keyed streams make useless.
2. **Exposure streams at level 4.** The recorded exposure equals the clean one for most rows,
   so `exposure/full` and `exposure/partial` publish raw output; inverted (PCG64DXSM recovery
   plus the order), they give the clean exposure, the scoring weight, of test rows whose
   artefact is not visible (37 of 4 000 test rows in a design probe: 45 differ, 8 exceed one
   year). Needs a break of PCG64DXSM and the order; accepted.
3. **Amount ratios at levels 0–3.** Two claims of one policy are consecutive draws of `amounts`
   and μ₀ cancels in their ratio, a function of two raw 52-bit keys; inverted, `amounts`
   gives the draws of test claims without their policies. No single draw is published raw;
   not exploitable as far as known.

## Practice suites

Two practice suites are defined like `suite-2027.1` and built by the same code, for tests,
rehearsals and a practice round of the leaderboard. They use the public practice key
`000102…1f` (the bytes 0 to 31), so their hidden tasks are hidden only in form: anyone can
rebuild them.

| | `suite-practice` | `suite-tiny` |
| --- | --- | --- |
| cells | the six cells above, without overrides | the same |
| tasks per cell | `O01` and `H01` (12 tasks) | the same |
| policies per task | 200,000, test share `"0.2"` | 2,000, test share `"0.2"` (400 test policies) |
| open seeds | `dgp_seed = 27900000 + 1000 * c + 1`, `seed = dgp_seed + 500` | `dgp_seed = 27950000 + 1000 * c + 1`, `seed = dgp_seed + 500` |

To build all files of a practice suite, from the root of a clone of the repository:

```bash
insbench suite build --suite suite-practice --all --key-file leaderboard/practice.key --out ../practice
```

`suite-practice` needs 312 MB on disk, 1.1 GB of memory and about a minute. `suite-tiny` needs 5 MB
and about ten seconds. It is for trying out the commands and the format, not for judging a model: with
1,600 training policies a `PoissonGLM` scores -0.78 on its task `L0-O01`, where it scores 0.98 on that
of `suite-practice`. It refuses to fit the `L3` tasks, which have too few claims for their vehicle
models and postcodes, and its Scores on `L4-O01` and `L4T-O01` are huge negative numbers.

The practice key is refused for every suite that is not a practice suite, and every other key
is refused for a practice suite.

## Immutability

A published suite never changes: its files, its manifest and its checksums stay as published,
and an error is corrected by a new suite (`suite-YYYY.N`). Every 1.x release regenerates the
open tasks of every suite published under major version 1. Scores compare within one suite and
one rule version only ([Stability](stability.md#suites-and-the-leaderboard)).
