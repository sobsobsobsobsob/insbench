# Results

Published results of the baseline models on the task suite (D-182, spec §14.14).

!!! note "To be completed by the package BASE"
    No suite result exists yet. The package BASE runs the reference entries on the 48 open
    tasks of `suite-2027.1` and writes the generated page `suite-2027.1-open.md` next to this
    one; this page then links to it. No number is given here before that run.

## What is published, and how

The seven reference entries of D-170 are fitted by `leaderboard/baselines/run.py` from the
published files only, with the library defaults of the baseline models declared in each
`submission.json`, so they take the path of any participant:

| Entry | Frequency model |
| --- | --- |
| `baseline-null` | `Null` |
| `baseline-glm` | `PoissonGLM` |
| `baseline-gam` | `PoissonGAM` |
| `baseline-lightgbm` | `LightGBMPoisson` |
| `baseline-glmm` | `PoissonGLMM` |
| `family-prior` | the zero-data family prior FR1 (spec §14.3); uses the generator code, which is its point |
| `family-dictionary` | the pair-conditional dictionary model FR2 (spec §14.3); uses the generator code |

The models of the severity and the pure premium of each entry are listed by BASE with the
results.

- **Before the release**, on the 48 open tasks: per cell the mean, the standard deviation and
  the per-world Scores of each entry, the class ceilings, and the standard deviation of paired
  differences per pair of baselines, which fixes the resolution of the leaderboard (D-158);
  and the family-risk criterion W4 ([Acceptance](../acceptance.md)).
- **After the suite is published**: all 120 tasks as reference pull requests; the hidden cells
  are scored by the leaderboard like any entry, and no hidden-cell result exists before the
  leaderboard opens.
- Learning curves on suite cells are not produced in this stage.

Baseline Scores are results, not part of the stability contract
([Stability](../stability.md#baseline-models)).

Results of earlier stages on the tuning worlds (levels 0–4, `dgp_seed` 0–19) are in the
[specification](../spec.md) and the [calibration record](../calibration.md).
