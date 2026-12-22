# The task suite

A *suite* is a frozen list of tasks (spec §14.4, D-158). A *cell* is one combination of level
preset, cell overrides and split kind; a *task* is one world of a cell: one `dgp_seed`, one
sample seed and one split of one size. An *open* task publishes its seeds, its truth and its
test labels. A *hidden* task publishes only the training part and the unlabelled test part;
its seeds are derived from a secret master key and are never published (spec §14.5).

!!! note "To be completed by the packages SUITE-A, DATA and CLI"
    This development version does not contain the suite code, the suite definitions or the
    built files yet. The commands that build, verify and read a suite (`insbench suite …`)
    and the functions of `insbench.suite` are added by those packages, which also complete
    this page with the commands, a worked example and the measured file sizes. The facts
    below are fixed by the specification.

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
- **Level 4.** The training part also holds the duplicate records of its policies (about 1,600);
  the test part holds originals only.

### Task labels

A task is labelled `<cell>-<O|H><ww>`: the cell, `O` for open or `H` for hidden, and the world
number with two digits, `01`–`08` for open and `01`–`12` for hidden tasks; for example
`L2-O03` or `L4T-H11`.

### Open tasks

For the cell index $c$ (0 for `L0` to 5 for `L4T`) and the world $w$ = 1, …, 8:

$$
\texttt{dgp\_seed} = 27\,100\,000 + 1000\,c + w, \qquad \texttt{seed} = \texttt{dgp\_seed} + 500 .
$$

| Cell | `dgp_seed` | `seed` |
| --- | --- | --- |
| `L0` | 27100001 – 27100008 | 27100501 – 27100508 |
| `L1` | 27101001 – 27101008 | 27101501 – 27101508 |
| `L2` | 27102001 – 27102008 | 27102501 – 27102508 |
| `L3` | 27103001 – 27103008 | 27103501 – 27103508 |
| `L4` | 27104001 – 27104008 | 27104501 – 27104508 |
| `L4T` | 27105001 – 27105008 | 27105501 – 27105508 |

An open task is one public call, for example (with the overrides of the cell, here none)

```python
make_task(2, n_policies=200_000, dgp_seed=27102003, seed=27102503).split("random", 0.2)
```

If the world of an open task cannot be built, the task takes the next world number (9, 10, …)
with the same label; the suite definition records the final seeds, and nothing searches for
them later.

### Hidden tasks

The `dgp_seed` and the sample seed of a hidden task are 128-bit values derived from the master
key; its sample streams are keyed, its policies are relabelled by a secret permutation, and the
claims are renumbered (spec §14.5, D-159, D-160). The test part of a hidden task has no claim
counts and no claims. This hides the world of the task, not the family of worlds it is drawn from:
the generator is public, and [Limitations](limitations.md#the-family-of-worlds-is-public) says
what knowing the family is worth.

## Practice suites

Two practice suites are defined like `suite-2027.1` and built by the same code, for tests,
rehearsals and the practice leaderboard. They use the public practice key
`000102…1f` (the bytes 0 to 31), so their hidden tasks are hidden only in form: anyone can
rebuild them.

| | `suite-practice` | `suite-tiny` |
| --- | --- | --- |
| cells | the six cells above, without overrides | the same |
| tasks per cell | `O01` and `H01` (12 tasks) | the same |
| policies per task | 200,000, test share `"0.2"` | 2,000, test share `"0.2"` (400 test policies) |
| open seeds | `dgp_seed` = 27 900 000 + 1000 $c$ + 1, `seed` = `dgp_seed` + 500 | `dgp_seed` = 27 950 000 + 1000 $c$ + 1, `seed` = `dgp_seed` + 500 |

The practice key is refused for every suite that is not a practice suite, and every other key
is refused for a practice suite.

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

Of the test part of a hidden task, only the features, the recorded exposure and the start date
are published (D-161, the owner's decision O5). `test_policies` has the same columns in open and
hidden tasks, so one pipeline serves both. Next to the task directories a suite has three files:
`manifest.json` (every file with its digests), `postcodes-2000.csv.gz` (`postcode_table(2000)`,
for the levels with postcodes) and `README.txt` (the layout and the reading rules).

The files are packed as one ZIP archive per cell and visibility, for example
`suite-2027.1-L4T-hidden.zip`. The archives, the manifest, the postcode table and the README are
the assets of the GitHub release `suite-2027.1`, which the owner publishes; the hidden archives
exist only there, while the open ones can also be rebuilt locally. Suite files are never
committed to the repository.

Read the floats with a correctly rounding parser, for example
`pandas.read_csv(..., float_precision="round_trip")`, or pandas 3.1 or newer; an empty field is
a missing value, and the column types and categories are in `task.json`.

## What the published files reveal

An attacker with the source code, every published file of the suite, the manifest and unlimited
computation short of breaking HMAC-SHA-256 cannot derive the key, the seeds, the test claims or
the truth of a hidden task. Three residuals remain (spec §14.5.8):

1. **Ties on the boundary start day of the out-of-time split (`L4T`).** Among the $m$ policies
   of the boundary day, $k$ of them in the test part, the test-side ones have the smaller
   generator ids (`lexsort((policy_id, -start_day))`, §12.9): at most
   $\log_2\binom{m}{k}$ bits of generator order; $m \approx n/1826 \approx 110$ at 200 000
   policies; 3.8 bits in a design probe ($n$ = 20 000, $m$ = 14, $k$ = 13). The generator
   order serves only attacks on consecutive outputs, which keyed streams make useless.
2. **Exposure streams at level 4.** The recorded exposure equals the clean one for most rows,
   so `exposure/full` and `exposure/partial` publish raw output; inverted (PCG64DXSM recovery
   plus the order), they give the clean exposure, the scoring weight, of test rows whose
   artefact is not visible (37 of 4 000 test rows in a design probe: 45 differ, 8 exceed one
   year). Needs a break of PCG64DXSM and the order; accepted.
3. **Amount ratios at levels 0–3.** Two claims of one policy are consecutive draws of `amounts`
   and $\mu_0$ cancels in their ratio, a function of two raw 52-bit keys; inverted, `amounts`
   gives the draws of test claims without their policies. No single draw is published raw;
   not exploitable as far as known.

## Immutability

A published suite never changes: its files, its manifest and its checksums stay as published,
and an error is corrected by a new suite (`suite-YYYY.N`). Every 1.x release regenerates the
open tasks of every suite published under major version 1. Scores compare within one suite and
one rule version only ([Stability](stability.md#suites-and-the-leaderboard)).
