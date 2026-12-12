# Benchmarks

Scripts that measure insbench as a whole: generation cost and the Scores of the
baselines. They are not part of the test suite (pytest collects only `tests/`
and `insbench/`) and are not shipped in the wheel. They need the package
installed (`pip install -e ".[dev,baselines]"`) and use only the standard
library besides it.

## `generation.py`: time and memory of 1,000,000 policies

Performance criterion of the overview (quality criteria and test strategy,
"Производительность"): 1,000,000 policies, frequency only, generated in under
10 s on one laptop core and within 2 GB of memory. It is checked before a
release, not in CI.

For each level the script runs `make_task(level, n_policies=1_000_000)` in a
fresh Python process with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS` and `MKL_NUM_THREADS` set to 1. It reports the import
time, the wall time of `make_task` (the time that is checked) and the peak
resident set size of the whole child process (from `resource.getrusage`;
not available on Windows, where only the time is checked). 2 GB is read as
2,000 MB of 10^6 bytes. The exit status is 1 when a budget is exceeded.

```bash
python benchmarks/generation.py                    # levels 0-2, 1,000,000 policies
python benchmarks/generation.py --levels 2 --n-policies 2000000
```

## `score_table.py`: Scores of the baselines by level and world

The table every stage report needs. `run` applies the data protocol of the
v0.1 acceptance test (docs/spec.md §9: 200,000 policies, `seed` 0,
`split("random", test_size=0.2)`, Scores on the test part) to a range of
`dgp_seed`, fits `Null`, `PoissonGLM`, `PoissonGAM` and `LightGBMPoisson`, and
appends one JSON line per world (Scores, timings, observed frequency, and at
level 0 the Wald p-value of the coefficient recovery). Knob overrides are given
as JSON. A world already in the output file with the same level and overrides
is skipped, so an interrupted run can be restarted. `--workers` runs worlds in
parallel processes (spawn context, one BLAS thread each); per world, expect
roughly 5-10 s at level 0 and 10-25 s at levels 1 and 2 on one laptop core.

`summary` prints, per level and set of overrides, the median, minimum and
maximum Score of each model, the number of worlds won by the expected winner
of the level (from the preset), the difference between its median and the
second-best median, and at level 0 the number of worlds with a GLM Score
≥ 0.95 and the smallest Wald p-value, as Markdown.

```bash
python benchmarks/score_table.py run tuning.jsonl --levels 1 2 --first 0 --last 99 --workers 4
python benchmarks/score_table.py run tuning.jsonl --levels 1 --first 0 --last 99 \
    --overrides '{"signal_strength": 0.45}'
python benchmarks/score_table.py summary tuning.jsonl
```

## Acceptance criteria and where they are defined

| Criterion | Defined in | Checked by |
| --- | --- | --- |
| Level 0: `PoissonGLM` Score ≥ 0.95 in each of `dgp_seed` 1000-1019 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 0: coefficient-recovery Wald p ≥ 0.001 in each of the 20 worlds | docs/spec.md §9, D-018 | `tests/test_acceptance.py` (slow) |
| Levels 1-2: expected winner best in ≥ 18 of 20 worlds, median gap ≥ 0.05 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Frequency: ΣN / Σe within ±2 % of `target_freq` on 1,000,000 policies | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| 1,000,000 policies in < 10 s on one core and < 2 GB | docs/PROJECT_OVERVIEW.md | `benchmarks/generation.py` |

`pytest --runslow tests/test_acceptance.py` runs the acceptance protocol in one
process (about 12 minutes on a laptop; peak memory about 4.5 GB, set by one
`PoissonGAM` fit at level 2). `score_table.py` computes the same Scores and adds the summary for
reports; its criteria lines are for reading, the tests are the check.

## Tuning worlds and acceptance worlds

Presets are tuned on `dgp_seed` 0-99 only. `dgp_seed` 1000-1019 are the
pre-registered acceptance worlds (docs/decisions.md D-023): run them only to
check the final presets, never to choose knobs. `score_table.py run` warns when
overrides are combined with acceptance worlds.
