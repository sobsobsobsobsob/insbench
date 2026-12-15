# Benchmarks

Scripts that measure insbench as a whole: generation cost, the class ceilings
of the levels, the Scores of the baselines and the realism of the generated
portfolios. They are not part of the test
suite (pytest collects only `tests/` and `insbench/`) and are not shipped in
the wheel. They need the package installed (`pip install -e ".[dev,baselines]"`)
and use only the standard library besides insbench and its core dependencies
(`realism.py` imports scipy).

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
- `--targets frequency severity pure_premium` scores more targets than the
  frequency (the default). Severity: `Null` and `GammaGLM`, and at a
  log-linear truth with amounts of finite variance (no tail with
  `tail_alpha` ≤ 2) the Wald p-value of the severity recovery. Pure premium:
  `Null`, `LightGBMTweedie` and the products `PoissonGLM x GammaGLM` and
  `LightGBMPoisson x GammaGLM`, which reuse their factors' predictions. Scores
  of other targets are stored as `"<target>/<model>"`; the frequency fields
  and the summary of a frequency-only run are those of v0.1.
  `--ceilings-only` cannot be combined with `--targets` other than
  `frequency` (ceilings exist for the frequency only).
- A world already in the output file with the same level, sample seeds,
  overrides, models and targets is skipped, so an interrupted run can be restarted.
  Files written before the class ceilings are refused (their truth differs).
- `--workers` runs worlds in parallel processes (spawn context, one BLAS
  thread each). Per world with the models, expect about 5 s at levels 0 and 1
  and up to about 25 s at level 2 on one laptop core (with all three targets
  about 9 s at level 0). A process that fits
  `PoissonGAM` at levels 0 and 1 (83 columns) peaks at about 2.7 GB; at level 2
  (173 columns: it also splines the ten noise features) it needs more, so keep `--workers` small on a 16 GB machine.

`summary` prints, per level, sample seeds, overrides and set of models, the
median, minimum and maximum of the ceilings (with `additive - linear` and
`1 - additive`) and of each Score; how many worlds meet each criterion of the
level; and the ranking of the competitors (in how many worlds each has the
highest Score, and the gap between the two best medians). With `--targets`, it
adds one table per further target (median, minimum, maximum and seconds of each
model), the severity Wald criterion at level 0 and the ranking of the
pure-premium models. The ranking is a result, not an acceptance criterion.

```bash
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 \
    --ceilings-only                              # the tuning record of D-053
python benchmarks/score_table.py run tuning-s05.jsonl --levels 1 --first 0 --last 99 --seed 0 \
    --ceilings-only --overrides '{"signal_strength": 0.5}'
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19 --workers 2
python benchmarks/score_table.py run scores-v02.jsonl --levels 0 1 2 --first 0 --last 19 --workers 3 \
    --targets frequency severity pure_premium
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
(level, world, n, target) with the Score, seconds and number of warnings of each fit;
every fitted model is deleted and garbage collected before the next. `--seed`,
`--overrides`, `--workers` and resuming work as in `score_table.py`; the
default worlds are `dgp_seed` 0-4.

`--target severity` fits `GammaGLM`; `--target pure_premium` fits
`LightGBMTweedie` and the product `PoissonGLM x GammaGLM`. Ceilings exist for
the frequency only, so for these targets the summary shows the median number
of training claims in their place. `LightGBMTweedie` keeps the fixed
hyperparameters of `LightGBMPoisson` and fits noise on small portfolios (median
Score -5.25, -3.12 and -10.05 at 10,000 policies at levels 0, 1 and 2 on the
default worlds `dgp_seed` 0-4; at level 2 still -2.4 at 25,000, -0.37 at
50,000 and 0.50 at 100,000 policies), and with about 450 training claims even
the correctly specified `GammaGLM` has a median Score of -0.15 at level 0
(three of the five worlds below 0): read the small sizes as the cost of
estimation, not as a property of the worlds.

`summary` prints, per level, sample seeds, overrides and target, one Markdown table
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
python benchmarks/learning_curves.py run curves-pp.jsonl --levels 0 1 2 --first 0 --last 4 \
    --target pure_premium --workers 4
python benchmarks/learning_curves.py summary curves.jsonl
```

## `realism.py`: generated portfolios against the calibration targets

For each available level (those `insbench.list_levels` marks as available),
severity setting and world, `run` generates `make_task(level,
n_policies=200_000, dgp_seed=..., seed=dgp_seed)` and computes, on all
policies of the task, the statistics a pricing actuary would compare with
published figures: claim frequency, share of policies with a claim, mean
exposure and share of full-year policies, mean, quantiles and coefficient of
variation of the claim amount, the share of the total from the largest 1 % and
0.1 % of claims and from the largest claim, observed against expected severity
and pure premium, the spreads and the correlation of log λ and log `mu_true`,
the oracle Ginis, and the dependence between the number and the size of
claims. The four settings are `default` (the level presets), `lognormal_tail`
and `gamma_tail` (the non-default settings of the v0.2 acceptance protocol,
spec §10.10) and `heavy_tail` (`tail_alpha` 1.5: infinite variance in the
continuous distribution, finite but huge over the key grid, D-067).
`--settings`, `--levels` and `--first`/`--last` choose a subset, `--seed` and
`--n-policies` the protocol, `--workers` the number of processes; repeated
values run once.

The report informs calibration, so it refuses the acceptance worlds
`dgp_seed` 1000-1019 (D-023) and levels this version does not implement,
before writing anything (exit status 2). Each row records the versions of
insbench and numpy; `run` skips the tasks the file already holds (resume) and
refuses a file written by other versions (exit status 1: start a new file
after an upgrade), and `summary` refuses a file whose rows come from more than
one version. `summary` prints one Markdown table per setting with the
calibration target where there is one and the median [min, max] over worlds
per level, then the mean ± standard error of the multi-claim relativity and
the seconds per task. The default run (240 tasks) takes about 3 minutes in one
process and 75-100 s with `--workers 3`. Results and their reading are in
docs/calibration.md, "Severity: achieved statistics of generated portfolios";
they are properties of the generator, not facts about real portfolios.

```bash
python benchmarks/realism.py run realism.jsonl --workers 3       # about 100 s
python benchmarks/realism.py run quick.jsonl --levels 0 --first 0 --last 4 \
    --settings default heavy_tail --n-policies 50000
python benchmarks/realism.py summary realism.jsonl
```

## Acceptance criteria and where they are defined

The criteria are checked in each of the 20 acceptance worlds `dgp_seed`
1000-1019 (`seed = dgp_seed`, 200,000 policies, ceilings and Scores on the test
part). All hold except the level-0 severity coefficient recovery, which fails
in `dgp_seed` 1015 (p = 1.06e-4, D-071). The owner decides whether that
criterion stays at 200,000 policies or moves to 1,000,000 (spec §11). Until
then `pytest --runslow` fails on
`test_level_0_severity_wald_p_value_at_least_0001_in_every_world`.

| Criterion | Defined in | Checked by |
| --- | --- | --- |
| Level 0: linear ceiling ≥ 1 − 10⁻⁶ | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 0: `PoissonGLM` Score ≥ 0.95 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 0: coefficient-recovery Wald p ≥ 0.001 | docs/spec.md §9, D-018 | `tests/test_acceptance.py` (slow) |
| Level 1: additive ceiling ≥ 0.98 and additive − linear ceiling ≥ 0.08 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Level 2: 1 − additive ceiling ≥ 0.08 | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Frequency: ΣN / Σe within ±2 % of `target_freq` on 1,000,000 policies (`dgp_seed` 1000, `seed` 1000, levels 0-2) | docs/spec.md §9 | `tests/test_acceptance.py` (slow) |
| Severity: Σ amount / ΣN within ±5 % of `target_sev` on 1,000,000 policies (`dgp_seed` 1000, `seed` 1000, levels 0-2, three severity settings) | docs/spec.md §10.10, D-071 | `tests/test_acceptance.py` (slow) |
| Level 0: severity coefficient-recovery Wald p ≥ 0.001 (`GammaGLM`) | docs/spec.md §10.10, D-071 | `tests/test_acceptance.py` (slow; fails in `dgp_seed` 1015, D-071) |
| The six severity knobs leave the policies, λ, the counts and the split unchanged; v0.1 world snapshots byte-identical | docs/spec.md §10.10 | `tests/test_acceptance.py` (slow), `tests/golden` |
| 1,000,000 policies in < 10 s on one core and < 2 GB | docs/PROJECT_OVERVIEW.md | `benchmarks/generation.py` |

At level 1 the margin 0.08 is about four times the estimation cost of the
83-parameter `PoissonGAM` at the protocol size (spec §9). At level 2 the
`PoissonGAM` has 173 columns and costs about 0.05, so there 0.08 is only about
1.6 times its cost; the level-2 preset is far above the margin on the tuning
worlds (spec §9 gives the numbers). Which baseline scores best is not
a criterion: `score_table.py` and `learning_curves.py` report it.

`pytest --runslow tests/test_acceptance.py` runs the acceptance protocol in one
process: about 75 s on a laptop, peak memory about 1.2 GB, set by the
1,000,000-policy checks. The only models it fits are `PoissonGLM` and
`GammaGLM` at level 0; `Null` and `Oracle` check the protocol itself, for every
target. `score_table.py`
computes the same ceilings and adds the Scores of all baselines for reports;
its criteria lines are for reading, the tests are the check.

## Tuning worlds and acceptance worlds

Presets are tuned on `dgp_seed` 0-99 only. `dgp_seed` 1000-1019 are the
pre-registered acceptance worlds (docs/decisions.md D-023): run them only to
check the final presets, never to choose knobs. Each acceptance world draws its
own portfolio (`seed = dgp_seed`), so it shares no policies with the tuning
worlds or with another acceptance world. `score_table.py run` and
`learning_curves.py run` warn when overrides are combined with acceptance
worlds; `realism.py run` refuses acceptance worlds.
