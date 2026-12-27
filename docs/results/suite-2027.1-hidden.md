<!-- The tables were written by a script from the ledger of the leaderboard (commit 3fc1eaa); do not edit them by hand. -->

# Reference results on the hidden tasks of suite-2027.1

The Scores of the seven reference entries on the hidden tasks of `suite-2027.1` (6 cells, 12 hidden
worlds each, 200,000 policies per task). Score 1 is the oracle, 0 the best constant. The leaderboard
scored them on 2026-12-27 (UTC) as reference rows, before it opened to participants.

**The [table of the leaderboard](../leaderboard/index.md) is the authoritative one.** This page copies
seven of its rows at one commit of the ledger and does not follow later changes. The [open
results](suite-2027.1-open.md) describe the entries and their settings.

## How to read the tables

- A cell shows the mean ± standard deviation of the Scores of its 12 hidden worlds. A world Score below 0
  counts as 0; (n*) says in how many worlds that happened.
- Hidden numbers are published to two decimals and never per world
  ([Rules](../leaderboard/rules.md#aggregation-per-cell)). The Score has no noise from the test claims,
  so more digits or the Score of a single world would tell something about the hidden truth
  ([Probing](../leaderboard/rules.md#probing-and-selection)).
- The standard deviation is a spread over worlds. The standard error of a mean is about sd / √12: a
  spread of 0.08 gives 0.02.
- All entries are scored on the same worlds. A difference between two entries is therefore more precise
  than the two means are. The spreads of these differences are published for the open worlds only.
- Differences of 0.01 to 0.02 between two entries are not evidence.
- At levels 0 to 2 `baseline-glmm` is the same model as `baseline-glm`.

The tables "Open − hidden" give the mean over the 8 open worlds minus the mean over the 12 hidden worlds.
A plus sign says that the entry scored lower on the hidden worlds. In brackets is the same difference in
standard errors; one standard error is √(a²/8 + b²/12), with the open spread a and the hidden spread b.
The leaderboard shows the mean of these differences over the cells. `baseline-null` has 0 in both parts
and is left out.

## Frequency

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-null` | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) |
| `baseline-glm` | 0.99 ± 0.00 | 0.78 ± 0.08 | 0.72 ± 0.03 | 0.12 ± 0.07 (1*) | 0.02 ± 0.04 (6*) | 0.01 ± 0.02 (9*) |
| `baseline-gam` | 0.97 ± 0.00 | 0.97 ± 0.04 | 0.74 ± 0.02 | 0.13 ± 0.08 (1*) | 0.06 ± 0.06 (3*) | 0.02 ± 0.03 (5*) |
| `baseline-lightgbm` | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.90 ± 0.01 | 0.77 ± 0.03 | 0.66 ± 0.02 | 0.65 ± 0.02 |
| `baseline-glmm` | 0.99 ± 0.00 | 0.78 ± 0.08 | 0.72 ± 0.03 | 0.65 ± 0.03 | 0.54 ± 0.03 | 0.54 ± 0.03 |
| `family-prior` | 0.90 ± 0.07 | 0.93 ± 0.10 | 0.76 ± 0.02 | 0.60 ± 0.05 | 0.52 ± 0.05 | 0.52 ± 0.05 |
| `family-dictionary` | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.92 ± 0.03 | 0.77 ± 0.03 | 0.64 ± 0.02 | 0.61 ± 0.02 |

| Open − hidden | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-glm` | 0.00 (+0.6) | +0.06 (+2.4) | −0.02 (−1.0) | +0.03 (+1.0) | +0.03 (+1.2) | −0.01 (−1.4) |
| `baseline-gam` | +0.01 (+3.8) | +0.01 (+1.0) | −0.01 (−0.4) | +0.03 (+0.9) | +0.02 (+0.7) | 0.00 (+0.2) |
| `baseline-lightgbm` | 0.00 (+0.9) | 0.00 (+0.3) | 0.00 (0.0) | 0.00 (−0.1) | +0.01 (+0.9) | −0.01 (−0.6) |
| `baseline-glmm` | 0.00 (+0.6) | +0.06 (+2.4) | −0.02 (−1.0) | +0.02 (+1.8) | +0.03 (+2.3) | 0.00 (−0.1) |
| `family-prior` | +0.03 (+1.4) | +0.03 (+1.0) | −0.03 (−1.5) | +0.03 (+1.3) | +0.01 (+0.4) | −0.05 (−2.1) |
| `family-dictionary` | +0.01 (+1.4) | 0.00 (−1.0) | 0.00 (−0.3) | 0.00 (+0.2) | +0.01 (+0.6) | 0.00 (0.0) |

## Severity

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-null` | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) |
| `baseline-glm` | 0.96 ± 0.01 | 0.84 ± 0.03 | 0.72 ± 0.03 | 0.61 ± 0.03 | 0.43 ± 0.07 | 0.36 ± 0.08 |

| Open − hidden | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-glm` | 0.00 (−0.3) | +0.01 (+0.8) | −0.01 (−1.1) | −0.02 (−2.0) | +0.02 (+0.7) | +0.05 (+1.6) |

## Pure premium

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-null` | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) |
| `baseline-glm` | 0.99 ± 0.00 | 0.82 ± 0.04 | 0.79 ± 0.03 | 0.40 ± 0.04 | 0.26 ± 0.06 | 0.26 ± 0.04 |
| `baseline-lightgbm` | 0.81 ± 0.03 | 0.89 ± 0.01 | 0.79 ± 0.02 | 0.68 ± 0.03 | 0.51 ± 0.04 | 0.50 ± 0.05 |

| Open − hidden | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-glm` | 0.00 (−0.5) | +0.03 (+2.3) | −0.02 (−1.1) | −0.01 (−0.8) | +0.04 (+1.8) | 0.00 (−0.2) |
| `baseline-lightgbm` | +0.01 (+0.5) | 0.00 (+0.8) | 0.00 (+0.2) | −0.01 (−1.2) | +0.01 (+0.3) | −0.01 (−0.5) |

## Differences of more than two standard errors

A hidden mean and a hidden spread can each be 0.005 away from the printed number. The last column gives
the range of the standardised difference that this leaves.

| Target | Entry | Cell | Hidden | Open | Open − hidden | In standard errors | Range given the rounding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frequency | `baseline-glm` | L1 | 0.78 ± 0.08 | 0.8397 ± 0.0244 | +0.06 | +2.42 | +2.1 to +2.8 |
| frequency | `baseline-gam` | L0 | 0.97 ± 0.00 | 0.9758 ± 0.0043 | +0.01 | +3.82 | +0.4 to +7.1 |
| frequency | `baseline-glmm` | L4 | 0.54 ± 0.03 | 0.5693 ± 0.0255 | +0.03 | +2.34 | +1.8 to +3.0 |
| frequency | `family-prior` | L4T | 0.52 ± 0.05 | 0.4732 ± 0.0488 | −0.05 | −2.08 | −2.4 to −1.8 |
| severity | `baseline-glm` | L3 | 0.61 ± 0.03 | 0.5885 ± 0.0170 | −0.02 | −2.04 | −2.8 to −1.4 |
| pure premium | `baseline-glm` | L1 | 0.82 ± 0.04 | 0.8509 ± 0.0197 | +0.03 | +2.29 | +1.8 to +2.9 |

## What the numbers show

- **Most means agree within what 8 and 12 worlds allow.** There are 51 comparisons of an open with a
  hidden mean, if the two names of the same model count once. In 45 of them the difference is at most two
  standard errors, in 6 it is more. By chance alone about 3 of 51 would be expected. The comparisons
  share their worlds, so they are not independent, and this is no test.
- **Only one of the six is beyond two standard errors whatever the rounding:** the frequency Score of
  `baseline-glm` in `L1`, which is the same model as `baseline-glmm` there, with 0.78 ± 0.08 on the
  hidden and 0.8397 ± 0.0244 on the open worlds. For the other five, and for 9 of the 45, the rounding
  leaves both answers open. The pure premium of `baseline-glm` is lower in `L1` too, but it uses the same
  frequency model on the same worlds and is no second piece of evidence.
- **The spread in `L1` is much larger on the hidden worlds** for three frequency models: 0.08 against
  0.0244 for `baseline-glm`, 0.04 against 0.0022 for `baseline-gam`, 0.10 against 0.0216 for
  `family-prior`. For `family-prior` this also holds in `L0`, with 0.07 against 0.0245. Its means there
  are lower as well, 0.90 against 0.9306 in `L0` and 0.93 against 0.9595 in `L1`, but these differences
  are only 1.4 and 1.0 standard errors. In other cells the hidden spread is the smaller one, for example
  0.02 against 0.0590 for `family-prior` in `L2`.
- **A rare draw explains the spread in `L1`; a fault does not.** Hidden worlds have 128-bit seeds. In a
  check with 600 other worlds that have such seeds, the Scores of the family prior follow the same
  distribution as those of 1000 worlds with small seeds (D-247). Twelve random worlds of this family give
  a spread as large as that of `family-prior` in `L1` in about 0.3 % of the draws, so the cell is unusual
  but possible. One world with a very non-linear truth would do it. The Scores of single hidden worlds
  are not published, so the numbers do not say whether it was one world or several.
- **The open worlds of `L1` were easy for the GLM.** The mean linear ceiling, the most that a linear model
  can reach, is 0.8480 on them and 0.82 on the 600 worlds of the check. A part of the difference between
  the open and the hidden mean comes from there.
- **Some half-widths of the open page are too small.** They assume that the hidden worlds vary like the
  open ones. The spread of a difference between two entries is at least the difference of their spreads.
  For `baseline-glm` and `baseline-lightgbm` in `L1` that is 0.07, and at least 0.06 given the rounding,
  against 0.0220 on the open worlds.
- **The order of the entries** by mean frequency Score is the same on both parts in `L0`, `L3`, `L4` and
  `L4T`, as far as two decimals show it. In `L1` and `L2` only `family-prior` changes its place: in `L1`
  it falls behind `baseline-lightgbm` and `family-dictionary`, in `L2` it moves ahead of `baseline-gam`.
  The hidden means differ there by 0.02 each time, which is not evidence.

These results hold for this generator and for the default settings of the library. They do not rank model
classes on real portfolios ([Limitations](../limitations.md)).

## Where the numbers come from

The models were fitted with insbench 1.0.0 on the published files of all 120 tasks and handed in as pull
requests, like any entry. The workflow "Leaderboard scoring" scored them on GitHub in mode `reference`,
with insbench 1.0.0, numpy 2.5.3, Python 3.12.15 and the rules 2027.1-r1.

| Entry | Pull request | Scoring run |
| --- | --- | --- |
| `baseline-null` | [#22](https://github.com/sobsobsobsobsob/insbench/pull/22) | [52040793819](https://github.com/sobsobsobsobsob/insbench/actions/runs/52040793819) |
| `baseline-glm` | [#23](https://github.com/sobsobsobsobsob/insbench/pull/23) | [52041359766](https://github.com/sobsobsobsobsob/insbench/actions/runs/52041359766) |
| `baseline-gam` | [#24](https://github.com/sobsobsobsobsob/insbench/pull/24) | [52041359766](https://github.com/sobsobsobsobsob/insbench/actions/runs/52041359766) |
| `baseline-lightgbm` | [#25](https://github.com/sobsobsobsobsob/insbench/pull/25) | [52041359766](https://github.com/sobsobsobsobsob/insbench/actions/runs/52041359766) |
| `baseline-glmm` | [#26](https://github.com/sobsobsobsobsob/insbench/pull/26) | [52041359766](https://github.com/sobsobsobsobsob/insbench/actions/runs/52041359766) |
| `family-prior` | [#27](https://github.com/sobsobsobsobsob/insbench/pull/27) | [52041359766](https://github.com/sobsobsobsobsob/insbench/actions/runs/52041359766) |
| `family-dictionary` | [#28](https://github.com/sobsobsobsobsob/insbench/pull/28) | [52041359766](https://github.com/sobsobsobsobsob/insbench/actions/runs/52041359766) |

The records are in the directory `leaderboard/results/suite-2027.1` of the branch `leaderboard-data`,
here at commit
[`3fc1eaa`](https://github.com/sobsobsobsobsob/insbench/commit/3fc1eaa5554dd0d788e155db57f4ac0455940c2f).
Their Scores of the open tasks are those of the [open results](suite-2027.1-open.md).
