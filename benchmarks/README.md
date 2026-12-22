# Benchmarks

Scripts that measure insbench as a whole: generation cost, the class ceilings
of the levels, the Scores of the baselines and the realism of the generated
portfolios, and the tools of the tuning rules (drift, level 4, the wide family) and of the family
risk. They are not part of the test
suite (pytest collects only `tests/` and `insbench/`) and are not shipped in
the wheel. They need the package installed (`pip install -e ".[dev,baselines]"`)
and use only the standard library besides insbench and its core dependencies
(`realism.py` and `family_risk.py` import scipy).

**`--override KEY=VALUE`** (repeatable; spec §14.3.8, D-174) on the `run`
commands of `score_table.py`, `drift_table.py`, `learning_curves.py` and
`realism.py` and on `screen` and `confirm` of `level4_tuning.py` sets one knob
on top of the preset: `KEY` is a knob of `insbench.config.KNOB_NAMES`, `VALUE`
is read as JSON, otherwise as a string (`--override world_structure=wide`).
The knobs are in the field `overrides` of every output line, and lines with
different overrides are summarized apart. A knob set twice to different values
is refused; so is a drift knob in `drift_table.py` with more than one
`--setting`, and a defect knob in `level4_tuning.py` (the rule and the twin
set those). With it every reserved and acceptance world is refused, also
1000-1019 and 2000-2019, where `--overrides` of `score_table.py` and
`learning_curves.py` only warns. Without `--override` the tools do what they
did before.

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

After the table it prints the largest `make_task` time and the largest peak
resident set size against their budgets. Since v0.4 the default levels are 0-4;
level 3 (vehicle models and postcodes, spec §12.7) and level 4 (level 3 with
a severity tail, drift and data defects, spec §13.10) have the same budget,
< 10 s and < 2 GB at 1,000,000 policies (spec §12.12, §13.12). Measured on a
laptop (`dgp_seed` 0, `seed` 0, v0.3 development tree): level 3 takes about
3.2 s and peaks at about 720 MB, like level 2.

At a level with data defects the table has two more columns: the time of the
observation layer alone (`insbench.corruption.observe`, spec §13.3), measured
inside `make_task` by wrapping the name `insbench.task` calls, and the number
of records of `task.data` (policies plus copies); `sum(N)/sum(e)` is then the
clean frequency of the policies (`task.clean_data(task.data)`), and the peak
memory is read before the clean data are built. Measured on a laptop under load
from other jobs (`dgp_seed` 0, `seed` 0, v0.4 development tree): level 4 takes
2.65 s, of which the observation layer takes 0.31 s, with a peak of 1,171 MB
and 1,010,037 records (level 3 in the same run: 1.61 s, 731 MB). The designs
expected about 2.5-3 s and 1.3-1.6 GB (spec §13.12).

```bash
python benchmarks/generation.py                    # levels 0-4, 1,000,000 policies
python benchmarks/generation.py --levels 4         # level 4 with the observation layer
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
  and exposures). The sample seed of an acceptance world (1000-1019,
  2000-2019) is refused unless that world is the only one run (exit status
  2): a portfolio is a function of its sample seed (D-058).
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
  overrides, models, targets and resolved knobs is skipped, so an interrupted
  run can be restarted. Lines since v0.3 store the resolved knobs (`knobs`),
  so a line computed before a preset changed is not reused and the summary
  flags a group with mixed knobs; lines written before v0.3 have no knobs and
  are matched without them (after a preset change of levels 0-2, start a new
  file). Files written before the class ceilings are refused (their truth
  differs).
- `--workers` runs worlds in parallel processes (spawn context, one BLAS
  thread each). Per world with the models, expect about 5 s at levels 0 and 1
  and up to about 25 s at level 2 on one laptop core (with all three targets
  about 9 s at level 0). A process that fits
  `PoissonGAM` at levels 0 and 1 (83 columns) peaks at about 2.7 GB; at level 2
  (173 columns: it also splines the ten noise features) it needs more, so keep `--workers` small on a 16 GB machine.

**Level 3** (v0.3, spec §12.12). `--levels 3` fits, besides the four models
above, `PoissonGLMM` and two diagnostic rows:

- `PoissonGLM-nohc`: `PoissonGLM` fitted and scored without the columns
  `vehicle_model` and `postcode` (dropped from `X` of the training and the
  test part before `fit` and `predict`; the v0.2 statsmodels path). Its fixed
  part is that of `PoissonGLMM`, so the gap between the two is the gain from
  the two hc effects (criterion L3.2).
- `PoissonGLMM-iid`: `PoissonGLMM(spatial=False)`, independent postcode
  effects, against the spatial prior of `PoissonGLMM`.

The flat `PoissonGLM` (and `PoissonGAM`) at level 3 has one free coefficient
per vehicle model and postcode; its D-045 `RuntimeWarning` about labels
without training claims is expected. The default `--levels` stays 0 1 2.

Since v0.3 every line also records:

- `shares`: the five shares of Var_R(log λ) of the world (`linear`,
  `nonlinear`, `vehicle_model`, `postcode`, `interaction`; the card's
  `world["reference"]["shares"]`, spec §12.6), also with `--ceilings-only`,
  which is the share step of the level-3 tuning rule (spec §12.7);
- `hc` when `X` has hc columns: the card's numbers of vehicle models and
  postcodes with policies and with claims in the task, and the numbers with
  training claims;
- per frequency model, a refused or failed fit (`ValueError`, which includes
  `numpy.linalg.LinAlgError`, or `RuntimeError`) as a NaN Score with
  `<model>_error`; the warnings of a fit as `<model>_warnings` (count) and
  `<model>_warning_texts` (distinct texts, each cut to 300 characters);
  for `PoissonGLMM` and `PoissonGLMM-iid` also `<model>_converged` and
  `<model>_variance_components`.

Lines written before v0.3 stay readable and resumable (they are matched
without knobs), and the summary of levels 0-2 is unchanged for them. A fit
whose Score is not finite is recorded like a failed fit (NaN and
`<model>_error`); a finite but huge negative Score (the flat GLM on a few
hundred claims) is a result and is kept.

At level 3, tuning world 0 (`seed` 0) in one process on an idle laptop took
14 s (`PoissonGLMM` 2.9 s, `PoissonGLMM-iid` 3.1 s, `PoissonGAM` 2.6 s,
`LightGBMPoisson` 2.1 s, `PoissonGLM-nohc` 1.0 s, the flat GLM 0.8 s,
generation 1.1 s), with a peak resident set of about 2.7 GB; under load from
other jobs the same world took about 26 s (`PoissonGLMM` about 8 s). The
§12.7 step-3 budget of 15 s for `PoissonGLMM` at 160,000 training policies
holds (the block Gram assembly of `insbench.baselines._sparse` halved the
fit time; before it, about 20 s). The ceilings-only run costs about 3 s per
world.

Tuning record of the level-3 preset (D-098, spec §12.7; tuning worlds only,
`seed` 0). Step 1, at `vehicle_model_weight` = `postcode_weight` = 0.15 on
`dgp_seed` 0-99, the shares of Var_R(log λ), median [min, max]:

| share | median [min, max] |
| --- | --- |
| `linear` | 0.5354 [0.4671, 0.5700] |
| `nonlinear` | 0.0463 [0.0309, 0.0736] |
| `vehicle_model` | 0.0905 [0.0844, 0.0991] |
| `postcode` | 0.0875 [0.0729, 0.0976] |
| `interaction` | 0.2377 [0.2165, 0.2664] |
| `vehicle_model` + `postcode` | 0.1778 [0.1640, 0.1967] |

Both conditions of the rule hold (smallest sum ≥ 0.12, median of each share
≥ 0.05). Step 2, on `dgp_seed` 0-19 at 200,000 policies: the L3.2 gap
(`PoissonGLMM` minus `PoissonGLM-nohc`) is positive in 20 of 20 worlds, median
0.0803, smallest 0.0520, sd 0.0131; the L3.1 gap (minus the flat `PoissonGLM`)
has median 0.5406, smallest 0.4453, sd 0.0550; spatial against iid is positive
in 20 of 20 worlds (median 0.0289, smallest 0.0139); the median Scores are
0.6669 (`PoissonGLMM`), 0.1323 (flat `PoissonGLM`) and 0.5866
(`PoissonGLM-nohc`). Step 3: `PoissonGLMM` took up to 15.1 s (world 16) in one
process with two BLAS threads, above the 15 s of the rule; instead of
lowering `n_postcodes`, the engine's Gram matrices are now assembled block by
block, which brings it to about 3-8 s with results that agree to rounding.
The provisional preset (400 models, 2000 postcodes, `spatial_range` 0.15, both
weights 0.15) is kept.

`summary` prints, per level, sample seeds, overrides and set of models, the
median, minimum and maximum of the ceilings (with `additive - linear` and
`1 - additive`) and of each Score; how many worlds meet each criterion of the
level; and the ranking of the competitors (in how many worlds each has the
highest Score, and the gap between the two best medians). At level 3 (and at
levels 0-2 when overrides add hc components) the table gains the five shares
and `share vehicle_model + postcode`, and the criteria lines are:

- L3.1: in how many worlds `PoissonGLMM` has a higher Score than the flat
  `PoissonGLM`, with the median, smallest and sd of the gap;
- L3.2: the same against `PoissonGLM-nohc`, with the tuning condition of
  spec §12.7 step 2 (positive in all tuning worlds 0-19, smallest ≥ 0.01);
- L3.3: in how many worlds the share sum is ≥ 0.08, the smallest, and the
  share conditions of the tuning rule (smallest ≥ 0.12; median of each share
  ≥ 0.05);
- spatial against iid: `PoissonGLMM` against `PoissonGLMM-iid` (a result);
- the number of vehicle models and postcodes with training claims.

The acceptance criteria (at least 18 of the 20 worlds 2000-2019) are quoted;
a refused fit counts as not higher, and refused and warned fits are listed
per comparison and per model. Medians, minima and maxima leave refused fits out
(`n/a` if all were refused). With `--targets`, it
adds one table per further target (median, minimum, maximum and seconds of each
model), the severity Wald criterion at level 0 and the ranking of the
pure-premium models. The ranking is a result, not an acceptance criterion.

**Level 4** (v0.4, spec §13.12, Reported results). `--levels 4` generates
each world twice: the level-4 task, whose data carry defects (missing values,
input errors, zero-claim copies, exposure artefacts), and its *twin*, the same
call with every defect knob at 0, which has the identical clean truth, claims
and test policies. All three targets run by default at level 4. Each model
gets three Scores on `split("random", 0.2)`:

- clean→clean: fitted on the twin's training part, scored on its test part;
- observed→observed: fitted on the observed training part, scored on the
  observed test part (the evaluation reads the clean truth and exposure);
- observed→clean: the same fit, predicting `task.clean_data(test)`.

The drop clean→clean minus observed→observed splits into a training side
(clean→clean minus observed→clean) and a prediction side (observed→clean
minus observed→observed). The models are the flat `PoissonGLM` and
`PoissonGAM`, `LightGBMPoisson`, `PoissonGLMM`, `PoissonGLM-nohc` and
`PoissonGAM-nohc` (both without `vehicle_model` and `postcode`), `GammaGLM`
and `LightGBMTweedie` (no products at level 4), and the three `Null`s. The
models of L4.1 are also fitted on the observed parts of
`split("out_of_time", 0.2)`. A fit that raises is recorded with its message
and a NaN Score, whatever the exception, as in `drift_table.py`. Each line
holds the observed→observed Scores under the usual keys (so the generic
summary works) and the rest under `level4`: per model the three Scores, both
fits' warnings and errors, and the out-of-time fit. It also holds the L4.3
quantities (shares, `1 - additive`, the frozen-time oracle on both splits
with τ̄ from the clean training policies, the tail threshold), the `Oracle`
check on both observed splits, the card's `achieved["observed"]` and the
realised defect shares against their rates.

`summary` adds a table with the three Scores, the drop and its two sides per
model (median over worlds), then these lines:

- L4.1: in how many worlds every fit on both observed splits succeeds with
  finite predictions > 0;
- the warnings other than the expected D-045 warnings of the flat GLM and GAM,
  listed for review: a warning cannot be traced to its source (`stacklevel`),
  and `insbench/baselines/_defects.py` itself never warns;
- L4.2: per model of the six, the worlds with observed→observed < clean→clean
  (the criterion asks for ≥ 18 of the 20 worlds 3000-3019), plus the flat GLM
  and GAM as reported only;
- L4.3 (a)-(d), the `Oracle` check, the realised defect shares, the records
  and the recorded frequency.

`--ceilings-only` at level 4 fits nothing and generates no twin. On the
v0.4 acceptance worlds 3000-3019 only the protocol runs: level 4,
`seed = dgp_seed`, no overrides, every model and target. Anything else is
refused there (exit status 2), and so is their sample seed on any other
world.

Smoke run (10,000 policies, tuning worlds 0-1, `seed` 0, one process under
load): 113 s for the two worlds, both of them generated twice and every model
fitted three times. At 10,000 policies the flat GLM and GAM give huge negative
Scores with D-045 warnings, and `PoissonGLMM` takes about 5 s. One world at
200,000 policies needs 31 fits (11 on each random split, 9 out of time) and
two generations. From the confirm measurement of `level4_tuning.py` below
(about 25 s for 11 fits), that is about 70 s per world in one process, with
peaks of about 4 GB (`PoissonGAM-nohc`). The 20 worlds 3000-3019 take about
25 min in one process, about 10 min with `--workers 3`.

```bash
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 \
    --ceilings-only                              # the tuning record of D-053
python benchmarks/score_table.py run tuning-s05.jsonl --levels 1 --first 0 --last 99 --seed 0 \
    --ceilings-only --overrides '{"signal_strength": 0.5}'
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19 --workers 2
python benchmarks/score_table.py run scores-v02.jsonl --levels 0 1 2 --first 0 --last 19 --workers 3 \
    --targets frequency severity pure_premium
python benchmarks/score_table.py run tuning3.jsonl --levels 3 --first 0 --last 99 --seed 0 \
    --ceilings-only                              # level-3 tuning, step 1: the shares
python benchmarks/score_table.py run models3.jsonl --levels 3 --first 0 --last 19 --seed 0 \
    --workers 2                                  # level-3 tuning, step 2: the L3.2 gap
python benchmarks/score_table.py run models4.jsonl --levels 4 --first 0 --last 4 --seed 0 \
    --workers 2                                  # level 4: three Scores per model, L4.1-L4.3
python benchmarks/score_table.py run v04.jsonl --levels 4 --first 3000 --last 3019 \
    --workers 2                                  # the v0.4 acceptance worlds (stage report)
python benchmarks/score_table.py summary scores.jsonl
```

## `level4_tuning.py`: the tuning rule of the level-4 preset

The tuning rule of spec §13.10 (D-140), as written. It raises only
`missing_rate` and `error_rate`, through nine candidates on top of the level-4
preset. The other values are fixed a priori (`FIXED_KNOBS`: level 3's knobs,
the tail 0.05 / 2.5, the drift values 0.5 / 0.25 / 0.03, `missing_mechanism`
MNAR, `duplicate_rate` 0.01, `exposure_error_rate` 0.0124), and the tool
refuses to run if the preset differs. Candidate j has `missing_rate`
`min(round(0.03 + 0.01 j, 2), 0.10)` and `error_rate` `min(round(0.01 +
0.005 j, 3), 0.05)`, the decimal literals of the spec (`python
benchmarks/level4_tuning.py candidates` prints them):

| j | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missing_rate` | 0.03 | 0.04 | 0.05 | 0.06 | 0.07 | 0.08 | 0.09 | 0.10 | 0.10 |
| `error_rate` | 0.01 | 0.015 | 0.02 | 0.025 | 0.03 | 0.035 | 0.04 | 0.045 | 0.05 |

- `screen` (step 1): every tuning world `dgp_seed` 0-99 with `seed` 0 at
  200,000 policies, `split("random", 0.2)`, no fit beyond `Null` (fitted on
  both splits, for reading). A world passes if:
  - L4.3 (a)-(d) hold: share sum ≥ 0.08, `1 - additive` ≥ 0.08, frozen-time
    oracle margin > 0, tail on;
  - each realised defect share lies within ±20 % (relative) of its rate: the
    card's missing cell share; the selected error cells
    (`Observed.statistics.selected_cells`, no-ops included) over n times the
    eligible columns; `n_copies` / n; `selected_artefacts` / n.

  One JSON line per (candidate, world). With `seed` 0 every tuning world has
  the same policies, so the four realised shares are the same in all 100
  worlds: in effect one draw per candidate.
- `confirm` (step 2): the worlds `dgp_seed` 0-19 with `seed` 0, and the noise
  runs `dgp_seed` 0 with `seed` 1-20. Per world it fits the six L4.2 models
  on the observed random split and on the twin (every defect knob at 0, shared
  by all candidates). It also fits the L4.1 models on both observed splits,
  and the six L4.2 models on the observed data and the twin of every noise
  run. One JSON line per world, sample seed, model, data version (`observed`
  or `clean`) and split. A job generates one task and fits the missing models
  of one (world, seed, version, split); its lines are written when it ends.
- `summary PATH...`: per candidate, the screen's worlds that pass and the
  smallest and largest value of each criterion, then `sd_m` (sample sd, ddof
  1, of ΔS = clean − observed over the noise runs). Per L4.2 model it gives
  the worlds with ΔS ≥ 4 sd_m, the smallest ΔS / sd_m and ΔS, the L4.1
  failures, the warnings (the expected D-045 ones apart), the runtime and
  peak memory, and the verdict of each step. The last line gives the result
  of the rule: the first candidate that passes both steps, the step to run
  next, or "ask the owner" when candidate 8 fails (step 3). A verdict is
  given only for a complete step at 200,000 policies; a smaller or partial
  run is marked "no verdict".
- Both commands resume: a line already in the file (same stage, world,
  sample seed, size, data version, split, model and resolved knobs) is
  skipped. `--workers N` runs jobs in spawned processes, one BLAS thread each,
  and the results do not depend on N. Every `dgp_seed` and `seed` must be in
  0-99, so the acceptance worlds and seeds 1000-1019, 2000-2019 and 3000-3019
  are refused (exit status 2). `--n-policies` exists for smoke tests only.

Smoke runs (candidate 0, laptop under load from other jobs):

- `screen` at 20,000 policies on worlds 0-1: 2.8 s. At 200,000 policies on
  worlds 0-3 with `--workers 2`: 4.2 s, a median of 1.8 s per world, peak RSS
  711 MB.
- `confirm` at 20,000 policies on worlds 0-1 with noise seeds 1-2 and
  `--workers 3`: 76 lines in 55 s (151 s summed over processes), peak RSS
  1.3 GB.
- A rerun of either command computes nothing.

Estimates at the protocol size:

- The screen takes about 100 × 2 s ≈ 3-4 min per candidate in one process,
  about 1 min with `--workers 4`.
- The confirmation needs per candidate 40 observed jobs (20 worlds × 2
  splits: 11 fits on the random split, 9 out of time) and 20 noise jobs (6
  fits each), plus 40 twin jobs (6 fits each) computed once for all
  candidates.
- One world at 200,000 policies (`dgp_seed` 2, candidate 0, `--workers 3`,
  under load) took 27 s of wall time:
  - observed random: 1.9 s to generate, 24.7 s of fits (`PoissonGAM-nohc`
    7.2 s, `PoissonGLMM` 5.5 s, `PoissonGAM` 3.9 s, `LightGBMTweedie` 2.8 s,
    `LightGBMPoisson` 2.5 s), peak RSS 3.8 GB;
  - observed out of time: 15.4 s of fits;
  - twin: 18.4 s of fits, peak RSS 4.2 GB (`PoissonGAM-nohc`).
- So the first candidate costs about 20 × 64 s + 20 × 38 s ≈ 34 min summed
  over processes, about 12-15 min with `--workers 3`. Each further candidate
  reuses the twins: about 21 min summed, 7-10 min with `--workers 3`. Spec
  §13.10 estimated 30-50 min per candidate.
- At about 4 GB per process, keep `--workers` at 3 or fewer on a 16 GB
  machine.

```bash
python benchmarks/level4_tuning.py candidates
python benchmarks/level4_tuning.py screen screen4.jsonl --candidates 0 --workers 4
python benchmarks/level4_tuning.py confirm confirm4.jsonl --candidates 0 --workers 3
python benchmarks/level4_tuning.py summary screen4.jsonl confirm4.jsonl
python benchmarks/level4_tuning.py screen smoke.jsonl --first 0 --last 1 --n-policies 20000
python benchmarks/level4_tuning.py confirm smoke.jsonl --first 0 --last 1 --noise-seeds 1-2 \
    --n-policies 20000 --workers 3               # a smoke test: no verdict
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

**Level 3** (spec §12.12): the frequency models are the flat `PoissonGLM`,
`PoissonGLMM`, `PoissonGLM-nohc`, `PoissonGAM`, `LightGBMPoisson` and
`PoissonGLMM-iid` (row names as in `score_table.py`), at the default sizes
10,000-200,000. A refused or failed fit is recorded as a NaN Score with
`<model>_error` and the run goes on; the warnings of each fit are counted
(`<model>_warnings`) and their texts kept (`<model>_warning_texts`); new lines
also list their `models`. Small level-3 portfolios are expensive for the
mixed model: on tuning worlds 0-1, `PoissonGLMM` took 8-31 s at 10,000 and
25,000 policies (one fit stopped after 50 penalty updates with a warning) and
about 60 s at 2,000; at 300 and 2,000 policies the flat GLM and the GAM refuse,
and at 300 `PoissonGLMM` fails (`RuntimeError`, penalised Hessian not
positive definite). These times were measured before the block Gram assembly
and with the former limit of 50 penalty updates (now 200), so a fit that
stopped at 50 updates may now run longer and converge. With the block Gram
assembly, world 1 at 300 policies no longer raises: it gives a fit that
reports convergence with a Score of about -6e109, which the scripts record as
a number (only non-finite Scores count as failed fits); world 0 still raises.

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
Medians leave refused fits out (`n/a` if all were refused); a median of
absolute value 10^6 or more (the flat GLM at small n) is printed with three
significant digits. Refused fits are listed after the table. At level 3 a
second table gives, per n, the number of worlds in which `PoissonGLMM` has a
higher Score than the flat `PoissonGLM`, `PoissonGLM-nohc` and
`PoissonGLMM-iid`: `k of m` over the worlds where neither fit warned, then
`D-045 k of m` over those whose only warnings were D-045 warnings (labels
without training claims, an estimate that may not exist; spec §12.12 counts
them separately), then `other warnings k of m` over those where one fit
raised another warning (no convergence); worlds with a refused fit are listed
as `refused` and not compared. The notes under the tables give, per model and
n, the worlds with warnings and, for lines of v0.3, how many of them had a
D-045 warning. A Score that is not finite is recorded as a failed fit.

**Level 4** (spec §13.12, Reported results). Each (world, n) is generated
twice, the level-4 task and its twin with every defect knob at 0, and the six
models of L4.2 (`LightGBMPoisson`, `PoissonGLMM`, `PoissonGLM-nohc`,
`PoissonGAM-nohc`, `severity/GammaGLM`, `pure_premium/LightGBMTweedie`, from
`score_table.py`) are fitted and scored on both. The observed Score is stored
under the model key, the clean one under `<key>-clean`. Such a line has the
target `L4.2`, and `--target` is refused with level 4. Every exception of a
fit is recorded as NaN with its message. The summary adds, per n, the number
of worlds in which the observed Score is lower than the clean one (`k of m`
over the worlds where both fits succeeded; refused fits are counted apart).
The worlds 3000-3019 (D-129) run only the protocol: level 4, `seed =
dgp_seed`, no overrides, sizes among the defaults. Smoke run (tuning worlds
0-1, `seed` 0, 5,000 and 10,000 policies, `--workers 2`): 4 jobs in 128 s.

```bash
python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9 --workers 2
python benchmarks/learning_curves.py run small.jsonl --levels 1 --first 0 --last 0 \
    --n-policies 10000 25000                     # about 2 s
python benchmarks/learning_curves.py run curves-pp.jsonl --levels 0 1 2 --first 0 --last 4 \
    --target pure_premium --workers 4
python benchmarks/learning_curves.py run curves_v03.jsonl --levels 3 --first 2000 --last 2019 \
    --workers 2                                  # reported results of v0.3 (spec §12.12)
python benchmarks/learning_curves.py run curves4.jsonl --levels 4 --first 0 --last 1 --seed 0 \
    --n-policies 10000 25000 --workers 2         # level 4 on tuning worlds
python benchmarks/learning_curves.py run curves_v04.jsonl --levels 4 --first 3000 --last 3019 \
    --workers 2                                  # reported results of v0.4 (spec §13.12)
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

**Level 4** (v0.4): for a task with data defects the statistics above are
computed on the clean policies (`task.clean_data(task.data)`, the data of the
same task without defects). A second table gives the realised defects of
the observed records. Each row shows the knob or the model's expectation and,
where D-132 gives one, the freMTPL2 aggregate (OpenML 41214):

| Row | Knob / expectation | freMTPL2 |
| --- | --- | --- |
| records; copies per policy | `duplicate_rate` | |
| policies with claims that have a zero-claim copy | `duplicate_rate` | ≤ 1.37 % (rows with claims with a zero-claim twin) |
| missing cells; records with a missing value | `missing_rate` | |
| cells changed by an input error (no-ops excluded) | `error_rate` | |
| broken consistency rules | | |
| records with recorded exposure > 1 | `exposure_error_rate` / 2 · P>1 = 0.181 % at level 4 | 0.181 % |
| mean excess above 1 year | 0.1085 years (spec §13.5) | 0.114 years |
| recorded frequency; recorded / clean total exposure | | |

The mean excess is a consistency check, not a target (spec §13.5).
Smoke run (`--levels 3 4 --settings default`, worlds 0-1, 20,000
policies, `--workers 2`): 3 s. At level 4: copies 1.07 %, claimants with a
copy 1.12 %, missing cells 2.96 %, changed cells 0.95 %, exposure > 1 on
0.190 % of records with a mean excess of 0.1083 years (medians over the two
worlds).

The report informs calibration, so it refuses the acceptance worlds
`dgp_seed` 1000-1019 (D-023), 2000-2019 (D-090) and 3000-3019 (D-129), their
use as `--seed`,
and levels this version does not implement, before writing anything (exit
status 2). Each row records the versions of
insbench and numpy; `run` skips the tasks the file already holds (resume) and
refuses a file written by other versions (exit status 1: start a new file
after an upgrade), and `summary` refuses a file whose rows come from more than
one version. `summary` prints one Markdown table per setting with the
calibration target where there is one and the median [min, max] over worlds
per level, then the mean ± standard error of the multi-claim relativity and
the seconds per task. Since level 4 is available, the default run has 400
tasks (it had 320 with levels 0-3): the 240 tasks of levels 0-2 took about 3 minutes in one process and
75-100 s with `--workers 3` (v0.2), and a level-3 task takes about 2.4 s
(median on tuning worlds 0-1, all four settings, one process under load from
other jobs). Results and their reading are in
docs/calibration.md, "Severity: achieved statistics of generated portfolios";
they are properties of the generator, not facts about real portfolios.

```bash
python benchmarks/realism.py run realism.jsonl --workers 3       # levels 0-4, 400 tasks
python benchmarks/realism.py run quick.jsonl --levels 0 --first 0 --last 4 \
    --settings default heavy_tail --n-policies 50000
python benchmarks/realism.py run defects.jsonl --levels 4 --settings default --workers 3
python benchmarks/realism.py summary realism.jsonl
```

## Acceptance criteria and where they are defined

The criteria of v0.1 and v0.2 are checked in each of the 20 acceptance worlds
`dgp_seed` 1000-1019 (`seed = dgp_seed`, 200,000 policies, ceilings and Scores
on the test part). The level-0 severity coefficient recovery failed in
`dgp_seed` 1015 at 200,000 policies (p = 1.06e-4, D-071); since the owner's
decision of 2026-12-17 (D-179) that criterion runs on 1,000,000 policies in
the worlds 1000-1019
(`test_level_0_severity_wald_p_value_at_least_0001_in_every_world`) and in
the fresh worlds 5000-5019
(`test_level_0_severity_wald_p_value_at_least_0001_in_every_fresh_world`),
with the threshold unchanged; its results are recorded in spec §10.10. The
criteria of v0.3 are checked in the 20 fresh worlds `dgp_seed` 2000-2019 with
the same protocol (D-090); their results are recorded after the acceptance
run.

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
| 1,000,000 policies in < 10 s on one core and < 2 GB (levels 0-4) | docs/PROJECT_OVERVIEW.md, docs/spec.md §12.12, §13.12 | `benchmarks/generation.py` |
| v0.3, L3.1-L3.3 at level 3 (worlds 2000-2019): `PoissonGLMM` beats the flat `PoissonGLM` and `PoissonGLM-nohc` in ≥ 18 of 20 worlds; hc share sum ≥ 0.08 in every world | docs/spec.md §12.12, D-085, D-090 | `tests/test_acceptance.py` (slow, `--runv03`); read in `score_table.py summary` |
| v0.3, frequency at level 3 (1,000,000 policies, `dgp_seed` = `seed` = 2000) and unchanged data at levels 0-2 (eight override sets, `dgp_seed` = `seed` = 2000) | docs/spec.md §12.12 | `tests/test_acceptance.py` (slow, `--runv03`) |
| v0.3, drift: every baseline scores lower out of time than at random, levels 0-3, worlds 2000-2019 | docs/spec.md §12.12, D-107 | `tests/test_acceptance_drift.py` (slow, `--rundrift --runv03`); read in `drift_table.py summary` |
| v0.4, L4.1 at level 4 (worlds 3000-3019): the `Null`s, flat `PoissonGLM` and `PoissonGAM`, `LightGBMPoisson`, `PoissonGLMM`, `GammaGLM` and `LightGBMTweedie` fit on the observed training part of both splits and predict finite values > 0 | docs/spec.md §13.12, D-129 | read in `score_table.py summary` (level 4) |
| v0.4, L4.2: Score observed < Score clean (twin) in ≥ 18 of 20 worlds for the six models | docs/spec.md §13.12 | read in `score_table.py summary` (level 4) |
| v0.4, L4.3 (a)-(d): share sum ≥ 0.08, 1 − additive ≥ 0.08, frozen-time oracle lower out of time, tail on, in every world | docs/spec.md §13.12 | read in `score_table.py summary` (level 4) |

The v0.3 tests on the worlds 2000-2019 are marked `v03_acceptance` and skipped
unless `--runv03` is given (`pytest --runslow --runv03`, plus `--rundrift` for
the drift criterion), so a routine `pytest --runslow` never scores those
worlds: spec §12.12 fixes the level-3 preset and the drift settings (D-098,
D-107) before any acceptance run.

At level 1 the margin 0.08 is about four times the estimation cost of the
83-parameter `PoissonGAM` at the protocol size (spec §9). At level 2 the
`PoissonGAM` has 173 columns and costs about 0.05, so there 0.08 is only about
1.6 times its cost; the level-2 preset is far above the margin on the tuning
worlds (spec §9 gives the numbers). Which baseline scores best is not
a criterion: `score_table.py` and `learning_curves.py` report it.

`pytest --runslow tests/test_acceptance.py` runs the acceptance protocols of
v0.1 and v0.2 in one process: about 75 s on a laptop in v0.2, peak memory
about 1.2 GB, set by the 1,000,000-policy checks. The only models it fits are
`PoissonGLM` and `GammaGLM` at level 0; `Null` and `Oracle` check the protocol
itself, for every target. With `--runv03` it adds the level-3 table (the flat
`PoissonGLM`, `PoissonGLMM` and `PoissonGLM-nohc`, with `Null` and `Oracle`),
the level-3 frequency check and the unchanged-data checks; measured on tuning
worlds with `seed = dgp_seed`, about 5 s per level-3 world on an idle laptop
and up to 30 s under load (`dgp_seed` 0-2), peak memory about 2 GB per world
(peak memory footprint 1.9-2.0 GB on `dgp_seed` 0 and 1), and 1.7 s and
0.8 GB for the frequency check and 3-9 s per level for the unchanged-data
checks (`dgp_seed` 5). The drift criterion
(`tests/test_acceptance_drift.py`), measured on tuning worlds 0 and 1, takes
about 14, 14, 24 and 28 s per world at levels 0-3 on an idle laptop (27 min to
about 1 h for 20 worlds and 4 levels) and peaks at 4.9 GB at level 2
(`PoissonGAM`). Neither run is measured yet on the worlds 2000-2019.
`score_table.py` computes the same ceilings and adds the Scores of all
baselines for reports; its criteria lines are for reading, the tests are the
check.

## Tuning worlds and acceptance worlds

Presets are tuned on `dgp_seed` 0-99 only. `dgp_seed` 1000-1019 are the
pre-registered acceptance worlds of v0.1 and v0.2 (docs/decisions.md D-023),
`dgp_seed` 2000-2019 those of the v0.3 criteria (D-090) and `dgp_seed`
3000-3019 those of v0.4 (D-129): run them only to check the final presets,
never to choose knobs. Each acceptance world draws its
own portfolio (`seed = dgp_seed`), so it shares no policies with the tuning
worlds or with another acceptance world. `score_table.py run` and
`learning_curves.py run` warn when overrides are combined with acceptance
worlds of either set and refuse the sample seed of an acceptance world on any
other world; `drift_table.py run` refuses its tuning options there;
`realism.py run` refuses every set of acceptance worlds and their seeds. On
the worlds 3000-3019, `score_table.py`, `learning_curves.py` and
`drift_table.py` run only the level-4 protocol (`seed = dgp_seed`, no
overrides or tuning options; level 4 only) and refuse anything else, and
`level4_tuning.py` refuses every seed outside 0-99.

The worlds 4000-4019, 5000-5019 and 10000-10999 are reserved for v1.0 (D-157)
and refused, as worlds and as sample seeds, by every script here that takes a
range of worlds; the one exception is `family_risk.py confirm` after the
registration entry. `generation.py` has no such guard: leave its `--dgp-seed`
outside these ranges. `wide_tuning.py` and
`family_risk.py` run on 0-99 (`wide_tuning.py margin` on 0-199).

## `wide_tuning.py`: the tuning procedure of the wide family

The measurements of D-174 (docs/spec.md §14.2.11) for `world_structure="wide"`
on tuning worlds, and the tables that decide which levels are candidates for
the wide family. Sample seed 0 everywhere. `measure`, `stepb` and `criteria`
run on `dgp_seed` 0-99 and `margin` on 0-199; any other world is refused
(exit status 2).

| Command | Step | What it measures |
| --- | --- | --- |
| `measure` | 1d, 2 | per level, structure and world: build time, `WorldError`, condition numbers of the centring fits, accepted candidate, correlation of log λ and log μ, and the inputs of the realism checks R1-R3 on the reference sample |
| `margin` | 1e | the non-linear share of every candidate the candidate rule tries, and its distance to `NU_MIN` |
| `stepb` | 1f | the dictionary model of `family_risk.py` against `LightGBMPoisson` at level 2, with step A and with step A + B |
| `criteria` | 1c | on 1,000,000 policies: `sum(N)/sum(e)` within 2 % of the target (levels 0-3) or of the period truth (level 4), mean severity within 5 % of `target_sev` at levels 0-2 in the three settings of §10.10, and the severity Wald p-value at level 0 (D-179) |
| `forms TOOL ...` | 1c, 1f | runs a command of another tool with the terms of step B switched on in every process |
| `summary` | 2-4 | the tables of §14.2.12, R1-R3, every criterion of step 1c, `S_ref(L, s)`, the step-B rule, the candidate levels and the no-go rule; writes nothing |

The other criteria of step 1c come from the level tools with `--override
world_structure=wide`: `score_table.py` (ceilings on worlds 0-99, models on
0-19), `drift_table.py` (screen on 0-99, confirmation on 0-19, noise runs with
`--seeds 1-20`) and `level4_tuning.py --candidates 7`. Candidate 7 has the rates
of the level-4 preset (D-140); candidate 0 is where that tuning started and
is another task, so its lines do not count here. `summary` takes their
files with `--scores`, `--drift`, `--level4` and `--criteria` (several files
each) and judges each criterion as its tuning rule measures it, for example
the drift margins at 4 sd (§12.12), not only their sign. A criterion **holds**
only if every world it asks for was measured, and **FAILS** as soon as the
measured worlds decide it; otherwise it is **open**, and so is the level.
`--partial` judges whatever is in the files, for a rehearsal; its output says
that it is not a record.

**Step B.** The rule of §14.2.6 has two conditions. `stepb` measures the
first (the advantage of the dictionary falls by at least 0.010). If it holds,
the second needs the level tools once more with step A + B: put
`wide_tuning.py forms` before the usual command and call the output file
`forms_...`, then pass those files to `summary` with `--forms-scores`,
`--forms-drift`, `--forms-level4` and `--forms-criteria`. The lines of the
level tools do not say which terms were on, so the file name is enforced. If
step B is adopted, run every wide command (`measure`, `fr1` and `fr2` included)
through `forms` and give those files to the plain options of `summary`: this
prints the tables of the family with step A + B. Files of the narrow structure
stay as they are.

**Files.** Each command appends one JSON line per job and skips what is in
the file, so the same command resumes an interrupted run; a line cut by the
interruption is computed again. A job that raises is named on stderr, the
others go on, and the exit status is 1. If a worker process dies (for example
for lack of memory) the command stops with a message instead of waiting. Two
processes must not write to one file. Every line of `wide_tuning.py` and
`family_risk.py` holds a digest of the constants of spec §14.2.10
(`constants`), and a file computed with other constants is refused: use a new
directory for each tuning pass, also for the level tools, whose lines have no
such digest. The level tools also do not repair a line cut by an
interruption: they stop with a JSON error (exit status 2) before computing
anything; delete the last line of the file and run the command again.

```bash
python benchmarks/wide_tuning.py measure measure.jsonl --first 0 --last 99 --workers 3
python benchmarks/wide_tuning.py margin margin.jsonl --first 0 --last 199 --workers 3
python benchmarks/wide_tuning.py stepb stepb.jsonl --first 0 --last 9 --workers 2
python benchmarks/wide_tuning.py criteria criteria.jsonl --first 0 --last 19 --workers 3
python benchmarks/wide_tuning.py forms score_table run forms_ceilings.jsonl --levels 2 --first 0 \
    --last 99 --seed 0 --ceilings-only --override world_structure=wide      # only for step B
python benchmarks/wide_tuning.py summary measure.jsonl margin.jsonl stepb.jsonl \
    --scores ceilings.jsonl models.jsonl --drift drift.jsonl --level4 screen4.jsonl confirm4.jsonl \
    --criteria criteria.jsonl
```

## `family_risk.py`: what knowing the generator is worth

The statistics FR1 and FR2 of docs/spec.md §14.3 (D-173) and the marks
`family_informative` of the leaderboard cells.

* `fr1`: the leave-one-out prior. The prediction for a world is the geometric
  mean of the true rates of all the other worlds of the family on the same rows,
  scaled to the world's own expected total, so it uses no training data; FR1 is
  the mean of `max(Score, 0)`.
* `fr2`: the dictionary. An additive model plus, for the best pairs, the ten
  leading directions of the interactions of the worlds 20-99, fitted on the
  training part of each task `dgp_seed` 0-19; FR2 is its mean Score minus
  `S_ref`. `--pca` adds the second line: directions of whole log truths, charged
  0.00025 per parameter.
* `summary`: `S_ref(L, s)`, the largest mean of `max(Score, 0)` over the
  baselines on worlds 0-19 (`PoissonGLMM` at levels 3-4 only), per level and
  structure and for the out-of-time cell L4T, from one or more `score_table.py`
  files, and the tables of §14.3.7. The rules (FR1 at most `S_ref` - 0.08, FR2
  at most -0.02) are judged only with a complete `S_ref` and, for FR2, on all
  20 tasks; the column "Missing" names the gaps.
* `confirm` computes FR1 on the reserved worlds 10000-10999 and counts their
  `WorldError`s; `mark` derives the marks from it and prints them, and with
  `--write` sets them in the rules file. Both need `--registered D-NNN`: an entry of docs/decisions.md
  numbered 210 or higher whose heading says "registration" or "registered" and
  whose section cites D-174 (§14.2.11, step 5). `mark` refuses a missing Score
  and a mark that is already set.

`fr1` and `fr2` run on `dgp_seed` 0-99 only. The reference rows
`family-prior` and `family-dictionary` of the leaderboard are the functions
`family_prior` and `family_dictionary` of this file. Resuming, failures and the
digest of the constants work as in `wide_tuning.py`.

```bash
python benchmarks/family_risk.py fr1 fr1.jsonl --structure wide --first 0 --last 99 --workers 3
python benchmarks/family_risk.py fr2 fr2.jsonl --structure wide --first 0 --last 19 --pca --workers 2
python benchmarks/family_risk.py summary fr1.jsonl fr2.jsonl --scores models_wide.jsonl models_narrow.jsonl
```

## `drift_table.py`: Scores out of time against random under drift

The drift criterion of v0.3 (docs/spec.md §12.12, D-107) and the tools of its
tuning rule. For each level, world and drift setting `run` generates one task
of 200,000 policies with the setting's overrides on the level preset (`F`:
`covariate_drift` 1, `concept_drift` 1, `inflation` 0 and the level trend κ =
`insbench.timeline.LEVEL_TREND`; `S`: `covariate_drift` 1, `inflation` r_S;
`P`: `covariate_drift` 1, `inflation` r_P), splits it at random and out of
time (`test_size` 0.2), fits the models of the setting's target on each
training part (frequency: `Null`, `PoissonGLM`, `PoissonGAM`,
`LightGBMPoisson`, `PoissonGLMM` at level 3; severity: `Null`, `GammaGLM`;
pure premium: `Null`, `LightGBMTweedie`) and writes one JSON line per (level,
world, setting) with both Scores, the margin ΔS = Score(random) -
Score(out_of_time), the Gini and calibration ratios, the warnings of each fit,
the `Oracle` check (Score 1 on both splits) and the frozen-time oracle (the
truth at the training mean start time). The settings (`SETTINGS`, `R_S`,
`R_P`, `P_CONCEPT_DRIFT`) are module constants, and κ is
`insbench.timeline.LEVEL_TREND`; `tests/test_acceptance_drift.py` imports them
from here, so they have one source. They were chosen by the tuning rule of
spec §12.12 on `dgp_seed` 0-99 (`seed` 0) and are recorded in D-107: κ =
-0.12, r_S = 0.10, r_P = 0.15, with `concept_drift` 0 in P because κ < 0.
r_S and r_P are the first candidates that pass the screen (r_S = 0.05 and
r_P = 0.10 fail it), and both are confirmed. None of the eight listed κ was
confirmed, so the negative candidates were continued in steps of 0.02
(D-125), and -0.12 passed the screen and the confirmation. Like the other
constants of v0.3 they have no source (D-091).

- `--proxies-only` fits only `Null`: the screen of the tuning rule (both
  proxies ≥ 0.02 in every world and level), about 1 s per (level, world,
  setting) at level 0 and 1-4 s at level 3.
- `--level-trend K` screens a candidate κ (a module constant, read when the
  world is built: each job sets it around `make_task` and checks the world
  holds it); `--overrides` changes one `--setting` (r_S, r_P); `--seeds 1-20`
  with `--first 0 --last 0` is the noise estimate of step 3.
- `--seed`, `--workers` and resuming work as in `score_table.py`. On the
  acceptance worlds (2000-2019 and 1000-1019) only the protocol runs: the
  tuning options are refused (exit status 2), and so are their sample seeds
  on other worlds (`--seed 2000`, `--seeds 1000-1019`).
- A fit, prediction or evaluation that raises (for example the
  `PoissonGLMM` `RuntimeError` on a Hessian that is not positive definite) is
  recorded with NaN Scores and its `error`, listed among the row's
  `failures`, and the run goes on; the summary lists the errors per model.
- Cost, one process on a laptop (tuning world 0, `seed` 0): all three
  settings about 37 s at level 0 and 71 s at level 3 (`PoissonGLMM` about
  11 s per fit); setting F alone about 63 s at level 2 (the GAM 45 s of it).
  Peak RSS about 2.1 GB at level 0, 1.9 GB at level 2 and 1.2 GB at level 3,
  set by `PoissonGAM`; keep `--workers` small on a 16 GB machine.

`summary` prints per setting, overrides, κ, mode and sampling a table per
level (median and smallest ΔS, worlds with a lower Score out of time, median
Scores, Gini and calibration ratios on both splits), the criterion over all
levels and worlds, the screen and the Oracle check; a seed-range group gives
the sd of the paired ΔS per level and model, and a world group with a matching
noise estimate in the same file adds the confirmation (ΔS ≥ 4 sd).

Tuning record of the drift settings (D-107, D-125; tuning worlds only). The
screen (step 2), smallest proxy over the 100 worlds per level, `Null` /
frozen-time oracle, in the order tried:

| candidate | level 0 | level 1 | level 2 | level 3 | screen |
| --- | --- | --- | --- | --- | --- |
| F, κ = -0.04 | 0.0267 / 0.0205 | 0.0407 / 0.0186 | 0.0314 / 0.0202 | 0.0368 / 0.0211 | fails |
| F, κ = -0.06 | 0.0718 / 0.0376 | 0.0775 / 0.0351 | 0.0596 / 0.0355 | 0.0708 / 0.0388 | passes |
| F, κ = -0.08 | 0.1368 / 0.0659 | 0.1153 / 0.0595 | 0.1246 / 0.0593 | 0.1369 / 0.0661 | passes |
| F, κ = -0.10 | 0.1893 / 0.1064 | 0.1906 / 0.0935 | 0.1925 / 0.0924 | 0.2130 / 0.1039 | passes |
| F, κ = +0.04 | -0.0005 / 0.0173 | 0.0001 / 0.0167 | -0.0000 / 0.0282 | 0.0007 / 0.0267 | fails |
| F, κ = +0.06 | 0.0041 / 0.0354 | 0.0058 / 0.0320 | 0.0068 / 0.0473 | 0.0112 / 0.0450 | fails |
| F, κ = +0.08 | 0.0204 / 0.0598 | 0.0230 / 0.0534 | 0.0276 / 0.0715 | 0.0346 / 0.0704 | passes |
| F, κ = +0.10 | 0.0492 / 0.0890 | 0.0530 / 0.0808 | 0.0523 / 0.0992 | 0.0663 / 0.1027 | passes |
| F, κ = -0.12 (D-125) | 0.3075 / 0.1601 | 0.2712 / 0.1377 | 0.2787 / 0.1355 | 0.2997 / 0.1532 | passes |
| S, r_S = 0.05 | 0.0228 / 0.0878 | 0.0049 / 0.0543 | 0.0118 / 0.0654 | 0.0272 / 0.0741 | fails |
| S, r_S = 0.10 | 0.2503 / 0.3645 | 0.1209 / 0.2208 | 0.1652 / 0.2717 | 0.2373 / 0.3099 | passes |
| P, r_P = 0.10 | 0.0078 / 0.0409 | 0.0046 / 0.0307 | 0.0106 / 0.0347 | 0.0101 / 0.0413 | fails |
| P, r_P = 0.15 | 0.0446 / 0.0887 | 0.0297 / 0.0661 | 0.0515 / 0.0752 | 0.0517 / 0.0895 | passes |

The confirmation (step 3): fits on `dgp_seed` 0-19 with `seed` 0, both splits
and the models of this script, and the sd of the paired margin per model and
level from the noise estimate (`dgp_seed` 0, `seed` 1-20, `--seeds 1-20`); a
candidate is confirmed if ΔS ≥ 4 sd for every model in every world. Per
candidate that passes the screen, the smallest ratio ΔS / sd over the models
and worlds of each level:

| candidate | level 0 | level 1 | level 2 | level 3 | result |
| --- | --- | --- | --- | --- | --- |
| F, κ = -0.06 | 1.6 | 2.4 | 3.3 | 1.6 | not confirmed |
| F, κ = -0.08 | 3.0 | 5.6 | 3.8 | 3.4 | not confirmed |
| F, κ = -0.10 | 3.2 | 4.9 | 6.4 | 4.1 | not confirmed |
| F, κ = +0.08 | 3.4 | 3.5 | 4.3 | 1.0 | not confirmed |
| F, κ = +0.10 | 6.0 | 3.8 | 6.5 | 1.9 | not confirmed |
| F, κ = -0.12 | 4.7 | 5.7 | 5.2 | 4.7 | confirmed |
| S, r_S = 0.10 | 7.8 | 5.0 | 6.0 | 6.9 | confirmed |
| P, r_P = 0.15 | 7.1 | 4.2 | 6.3 | 5.5 | confirmed |

With the chosen settings every model scores lower out of time in every world
and at every level; the smallest margins are 0.1312 for F (`PoissonGAM`,
level 1, world 14), 0.1486 for S (`Null`, level 1, world 3) and 0.0297 for P
(`Null`, level 1, world 3), and the `Oracle` scores 1 on both splits in every
row. In the first confirmation run (κ = -0.06) one `PoissonGLMM` fit (world
11, level 3, out of time) stopped at the former limit of 50 penalty updates;
it converges at update 57, which is why the limit is now 200. The per-model
sds and smallest margins of the chosen settings are in D-107.

**Level 4** (v0.4). `--levels 4` applies the settings to the level-4 preset,
whose data carry defects: the models are fitted and scored on the observed
parts (the evaluation reads the clean truth), and the `Oracle` must still
score 1. The frozen-time oracle reads clean values: τ̄ is the mean start time
of the distinct training policies (`task.clean_data(train)`, copies not
counted), and the test policies are predicted from their clean features and
exposure, as L4.3 (c) defines it. Levels 0-3 are computed as before, and the
default `--levels` stays 0-3 (the drift criterion). Level 4 is reported only;
no twin is fitted here, and the summary's criterion, screen and
confirmation lines read levels 0-3 only (level 4 gets a line of its own). The
worlds 3000-3019 are refused at every level: spec §13.12 defines no drift
protocol on them, and the settings would replace the drift knobs of the
level-4 preset. Smoke run (level 4, tuning worlds 0-1, `seed` 0): `--proxies-only`
for the three settings took 6 s with `--workers 2`, and setting S with
`GammaGLM` took 2.2 s for world 0. Every model scored lower out of time, and
the `Oracle` scored 1.

```bash
python benchmarks/drift_table.py run screen-F.jsonl --levels 0 1 2 3 --first 0 --last 99 --seed 0 \
    --setting F --level-trend -0.04 --proxies-only --workers 4
python benchmarks/drift_table.py run drift4.jsonl --levels 4 --first 0 --last 19 --seed 0 \
    --workers 3                                  # level 4: drift on observed data (reported)
python benchmarks/drift_table.py run confirm.jsonl --first 0 --last 19 --seed 0 --workers 3
python benchmarks/drift_table.py run confirm.jsonl --first 0 --last 0 --seeds 1-20 --workers 3
python benchmarks/drift_table.py summary confirm.jsonl
```
