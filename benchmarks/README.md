# Benchmarks

Scripts that measure insbench as a whole: generation cost, the class ceilings
of the levels and the Scores of the baselines. They are not part of the test
suite (pytest collects only `tests/` and `insbench/`) and are not shipped in
the wheel. They need the package installed (`pip install -e ".[dev,baselines]"`)
and use only the standard library besides it.

## `generation.py`: time and memory of 1,000,000 policies

Performance requirement of the overview (section "Code standards"): 1,000,000
policies, frequency only, generated in under 10 s on one laptop core and within
2 GB of memory. It is checked before a release, not in CI.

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

## `score_table.py`: ceilings and Scores by level and world

The table every stage report needs. `run` applies the data protocol of the
v0.1 acceptance test (docs/spec.md §9: 200,000 policies, `seed = dgp_seed`,
`split("random", test_size=0.2)`, everything on the test part) to a range of
`dgp_seed`. For each world it computes the class ceilings of the test part
(`Task.ceilings`: the largest Score that a log-linear model on the linear
design and an additive model can reach, from the truth), fits `Null`,
`PoissonGLM`, `PoissonGAM` and `LightGBMPoisson` on the training part and
scores them, and appends one JSON line (ceilings, Scores, timings, observed
frequency, and for a log-linear truth the Wald p-value of the coefficient
recovery).

- `--seed N` uses one sample seed for every world instead of `seed = dgp_seed`
  (`--seed 0` is the sampling of the tuning runs, those of D-028 and those of
  the revision recorded in D-053, in which all worlds have the same features
  and exposures).
- `--ceilings-only` fits no model: about 0.2-0.6 s per world instead of 5-25 s,
  enough to tune the presets against the ceiling criteria.
- `--overrides` takes knob overrides as JSON.
- A world already in the output file with the same level, sample seeds,
  overrides and models is skipped, so an interrupted run can be restarted.
  Files written before the class ceilings are refused (their truth differs).
- `--workers` runs worlds in parallel processes (spawn context, one BLAS
  thread each). Per world with the models, expect about 5 s at levels 0 and 1
  and up to about 25 s at level 2 on one laptop core. A process that fits
  `PoissonGAM` at levels 0 and 1 (83 columns) peaks at about 2.7 GB; at level 2
  (173 columns: it also splines the ten noise features) it needs more, so keep `--workers` small on a 16 GB machine.

`summary` prints, per level, sample seeds, overrides and set of models, the
median, minimum and maximum of the ceilings (with `additive - linear` and
`1 - additive`) and of each Score; how many worlds meet each criterion of the
level; and the ranking of the competitors (in how many worlds each has the
highest Score, and the gap between the two best medians). The ranking is a
result, not an acceptance criterion.

```bash
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 \
    --ceilings-only                              # the tuning record of D-053
python benchmarks/score_table.py run tuning-s05.jsonl --levels 1 --first 0 --last 99 --seed 0 \
    --ceilings-only --overrides '{"signal_strength": 0.5}'
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19 --workers 2
python benchmarks/score_table.py summary scores.jsonl
```

## `learning_curves.py`: Scores against the number of policies

For each level, world and size n (by default 10,000, 25,000, 50,000, 100,000
and 200,000 policies; `--n-policies` chooses others), `run` generates
`make_task(level, n_policies=n, dgp_seed=..., seed=dgp_seed)`, splits it with
`split("random", test_size=0.2)`, fits `PoissonGLM`, `PoissonGAM` and
`LightGBMPoisson` on the training part and scores them on the test part, and
computes the class ceilings of that test part. A smaller task is a prefix of a
larger one with the same seeds (spec §2), so the curve of a world follows one
growing portfolio; n = 200,000 is the acceptance protocol. One JSON line per
(level, world, n) with the Score, seconds and number of warnings of each fit;
every fitted model is deleted and garbage collected before the next. `--seed`,
`--overrides`, `--workers` and resuming work as in `score_table.py`; the
default worlds are `dgp_seed` 0-4.

`summary` prints, per level, sample seeds and overrides, one Markdown table
with a row per n: the number of worlds, the median Score of each model, the
median linear and additive ceilings and the median seconds per job, followed by
the fits that raised warnings. A Score is comparable between models at the same
n, not across n or levels. The ceilings are the in-sample optima of each class
on the same test part. The gap between a model and its class's ceiling is its
estimation cost, which shrinks with n, plus its approximation error against the
class (for `PoissonGAM`, fixed-knot clamped splines: 0.001-0.011 at 200,000
policies), which does not; and on a small test part the in-sample optimum is
itself optimistic (by 0.05-0.08 at n = 10,000, about 0.003 at n = 200,000).

```bash
python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9 --workers 2
python benchmarks/learning_curves.py run small.jsonl --levels 1 --first 0 --last 0 \
    --n-policies 10000 25000                     # about 2 s
python benchmarks/learning_curves.py summary curves.jsonl
```

## Acceptance criteria and where they are defined

All criteria hold in each of the 20 acceptance worlds `dgp_seed` 1000-1019
(`seed = dgp_seed`, 200,000 policies, ceilings and Scores on the test part).

| Criterion | Defined in | Checked by |
| --- | --- | --- |
| Level 0: linear ceiling ≥ 1 − 10⁻⁶ | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 0: `PoissonGLM` Score ≥ 0.95 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 0: coefficient-recovery Wald p ≥ 0.001 | docs/spec.md §9, D-018 | `tests/test_acceptance.py` (slow) |
| Level 1: additive ceiling ≥ 0.98 and additive − linear ceiling ≥ 0.08 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 2: 1 − additive ceiling ≥ 0.08 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Frequency: ΣN / Σe within ±2 % of `target_freq` on 1,000,000 policies (`dgp_seed` 1000, `seed` 1000, levels 0-2) | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| 1,000,000 policies in < 10 s on one core and < 2 GB | docs/PROJECT_OVERVIEW.md | `benchmarks/generation.py` |

At level 1 the margin 0.08 is about four times the estimation cost of the
83-parameter `PoissonGAM` at the protocol size (spec §9). At level 2 the
`PoissonGAM` has 173 columns and costs about 0.05, so there 0.08 is only about
1.6 times its cost; the level-2 preset is far above the margin on the tuning
worlds (spec §9 gives the numbers). Which baseline scores best is not
a criterion: `score_table.py` and `learning_curves.py` report it.

`pytest --runslow tests/test_acceptance.py` runs the acceptance protocol in one
process: about 40 s on a laptop, peak memory about 1.2 GB, set by the frequency
check. The only model it fits is `PoissonGLM` at
level 0; `Null` and `Oracle` check the protocol itself. `score_table.py`
computes the same ceilings and adds the Scores of all baselines for reports;
its criteria lines are for reading, the tests are the check.

## Tuning worlds and acceptance worlds

Presets are tuned on `dgp_seed` 0-99 only. `dgp_seed` 1000-1019 are the
pre-registered acceptance worlds (docs/decisions.md D-023): run them only to
check the final presets, never to choose knobs. Each acceptance world draws its
own portfolio (`seed = dgp_seed`), so it shares no policies with the tuning
worlds or with another acceptance world. `score_table.py run` and
`learning_curves.py run` warn when overrides are combined with acceptance
worlds.
