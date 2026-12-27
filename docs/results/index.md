# Results

Published results of the baseline models on the task suite (D-182, spec §14.14).

- **[Baseline results on the open tasks of `suite-2027.1`](suite-2027.1-open.md)**: seven reference
  entries on 48 tasks, first run on 2026-12-22 (D-234) and repeated with insbench 1.0.0, with the same
  Scores.
- **[Reference results on the hidden tasks of `suite-2027.1`](suite-2027.1-hidden.md)**: the same
  entries on 72 tasks, scored by the leaderboard on 2026-12-27 (D-247), with a comparison of the open and
  the hidden means.

The leaderboard is open to entries. Its [table](../leaderboard/index.md) is the authoritative one.

The mean frequency Scores, over 8 open / 12 hidden worlds per cell (1 is the oracle, 0 the best constant;
the two pages have the spreads):

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-glm` | 0.99 / 0.99 | 0.84 / 0.78 | 0.70 / 0.72 | 0.15 / 0.12 | 0.05 / 0.02 | 0.00 / 0.01 |
| `baseline-gam` | 0.98 / 0.97 | 0.98 / 0.97 | 0.73 / 0.74 | 0.16 / 0.13 | 0.08 / 0.06 | 0.02 / 0.02 |
| `baseline-lightgbm` | 0.93 / 0.93 | 0.95 / 0.95 | 0.90 / 0.90 | 0.77 / 0.77 | 0.67 / 0.66 | 0.64 / 0.65 |
| `baseline-glmm` | 0.99 / 0.99 | 0.84 / 0.78 | 0.70 / 0.72 | 0.67 / 0.65 | 0.57 / 0.54 | 0.54 / 0.54 |
| `family-prior` | 0.93 / 0.90 | 0.96 / 0.93 | 0.73 / 0.76 | 0.63 / 0.60 | 0.53 / 0.52 | 0.47 / 0.52 |
| `family-dictionary` | 0.94 / 0.93 | 0.95 / 0.95 | 0.92 / 0.92 | 0.77 / 0.77 | 0.65 / 0.64 | 0.61 / 0.61 |

How to read it:

- In 45 of 51 comparisons of an open with a hidden mean, over all three targets, the difference is at most
  two standard errors. The page of the hidden results lists the other six. The largest difference in the
  table is that of `baseline-glm` and `baseline-glmm`, the same model, in `L1`; the
  page says what is known about it.
- The two `family` entries use the public code of the generator. `family-prior` sees no claim of the
  task except their total. They are not models for real data.
- `baseline-glm` and `baseline-gam` fall at levels 3 and 4, because they fit one coefficient per vehicle
  model and per postcode without shrinkage. A GLM that groups or leaves out these columns is another
  model; it is not in the table.
- The Scores hold for this generator. They do not rank model classes on real portfolios
  ([Limitations](../limitations.md)).

## What is published, and how

The seven reference entries of D-170 are fitted by `leaderboard/baselines/run.py` on the
training part of each task, with the library defaults of the baseline models. They are fitted on the
[published files](../suite.md#read-the-files), take the path of any participant and declare in
`submission.json` what they use:

| Entry | Frequency model |
| --- | --- |
| `baseline-null` | `Null` |
| `baseline-glm` | `PoissonGLM` |
| `baseline-gam` | `PoissonGAM` |
| `baseline-lightgbm` | `LightGBMPoisson` |
| `baseline-glmm` | `PoissonGLMM` |
| `family-prior` | the zero-data family prior FR1 (spec §14.3); uses the generator code and other worlds, which is its point |
| `family-dictionary` | the pair-conditional dictionary model FR2 (spec §14.3); uses the generator code and other worlds |

The page of the open results lists the models of the severity and the pure premium.

- **On the 48 open tasks**: per cell the mean, the standard deviation and the per-world Scores of each
  entry, the class ceilings, and the standard deviation of paired differences per pair of baselines,
  from which the resolution of the leaderboard follows (D-158); and the family-risk criterion W4
  ([Acceptance](../acceptance.md)).
- **On the 72 hidden tasks**: per cell the mean and the standard deviation to two decimals and the number
  of worlds with a Score below 0, never a Score per world
  ([Rules](../leaderboard/rules.md#aggregation-per-cell)). The leaderboard scored the entries from pull
  requests, like any entry.
- Learning curves on suite cells are not produced in this stage.

Baseline Scores are results, not part of the stability contract
([Stability](../stability.md#baseline-models)).

Results of earlier stages on the tuning worlds (levels 0–4, `dgp_seed` 0–19) are in the
[specification](../spec.md) and the [calibration record](../calibration.md).
