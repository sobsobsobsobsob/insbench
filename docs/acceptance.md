# Acceptance of v1.0

v1.0 changes no data of levels 0–4, so its acceptance protocol has three parts (spec §14.14,
D-184): the frozen data and the family-risk rules (W1, W3, W4), the D-071
severity criterion at its decided size, and a checklist of the deliverables (X1–X14). The
overview's two acceptance clauses are X10 (an external participant submits without help) and
X11 (generation of the whole suite is reproduced in CI). No threshold, criterion or world list
of this page is changed after its run.

GitHub Actions runs for the repository since 2026-12-22 (D-238). A result on this page was
measured locally unless it names a run.

`1.0.0rc1` was accepted locally: X1–X8 and X12 hold. X9 and X11, the gates on the release commit,
hold since 2026-12-26; the release record `docs/release-records/1.0.0.md` names their runs. insbench
1.0.0 and `suite-2027.1` were published on that day. X10 needs an outside person, and the release did
not wait for it (D-242). X13 is complete since the leaderboard of `suite-2027.1` opened on the same
day with its seven reference rows (D-247, D-248).

## Pre-registered worlds

| `dgp_seed` | Criteria | Registered before any world of the range exists |
| --- | --- | --- |
| 4000–4019 | none (W2 lapsed, D-217); never built, and stays reserved | — |
| 10000–10999 | W3 | D-227, committed before the run |
| 5000–5019 | the D-071 criterion | D-179 |
| 1000–1019, 2000–2019, 3000–3019 | the criteria of v0.1–v0.4, unchanged, with the D-071 criterion at 1,000,000 policies on 1000–1019 | D-023, D-090, D-129 |

Tuning uses `dgp_seed` 0–99 only. The benchmark tools refuse 3000–3019 and the ranges registered later
outside their protocol. For changed knobs on 1000–1019 and 2000–2019 `score_table.py` and
`learning_curves.py` only warn (D-155).

The worlds 1000–1019 were not fresh for the criteria of v0.1 and v0.2. On 2026-12-12 they had been run
once under the first criterion of v0.1, which held in all of them. After a design review the generator
and the criteria were changed on the same day, and the same worlds were run again (D-057, D-250). Probes
made during the design of v0.3 also looked at them, so v0.3 got worlds of its own (D-090).

## The D-071 severity criterion

In each world `d` of 1000–1019 and of 5000–5019: `make_task(0, n_policies=1_000_000,
dgp_seed=d, seed=d)`, the training part of `split("random", test_size=0.2)` (800,000 policies),
a `GammaGLM()` fitted on it and `coefficient_recovery(task, gamma, target="severity")`.
Criterion: the robust joint Wald p-value is at least 0.001 in every world (D-071 as amended by
D-179). The worlds 5000–5019 are the independent check: the 1,000,000-policy portfolio of world
1015 contains its 200,000-policy portfolio, so its result is accepted whatever it is.

**Result** (as measured): the one run of 2026-12-17 at commit `895f76a`
(`pytest --runslow tests/test_acceptance.py -k severity_wald`, macOS arm64, Python 3.12.15,
numpy 2.5.3; 38 s and 1.36 GB peak resident memory for both tests). Both tests pass.

| Worlds | Worlds with p ≥ 0.001 | Smallest p (world) |
| --- | --- | --- |
| 1000–1019 | 20 of 20 | 0.0453 (1001) |
| 5000–5019 | 20 of 20 | 0.0645 (5003) |

World 1015 has p = 0.331 (W = 42.29 on 39 degrees of freedom, 44,487 training claims). One p of
the 40 is below 0.05, as expected under the null (about 2 of 40). Each world has 800,000
training policies and 43,987 to 45,049 claims. The per-world table is in spec §10.10.

## Frozen data and family risk (W1, W3, W4)

| # | Criterion | Worlds | Consequence of failure, fixed in advance |
| --- | --- | --- | --- |
| W1 | The data equal those of v0.4: `tests/test_frozen.py` green and every golden data file unchanged | the golden cells | the stage does not close |
| W3 | The zero-data family prior FR1 stays at least 0.08 below the reference Score, at each level | 10000–10999 | the cells of the level carry the mark `family-informative` |
| W4 | The pair-conditional dictionary model FR2 is at most −0.02 per cell, on the 8 open tasks of the cell | open tasks of `suite-2027.1` | the cell carries `family-informative` |

**Result of W1**: holds. `tests/test_frozen.py` is green in every environment of X1 and X8, and no
golden data file of v0.4 changed since its merge (`git diff 9b877de 43d37a8 -- tests/golden/data`
shows one new file, `keyed_streams.json`, for streams that v0.4 did not have).

**Result of W3** (as measured, D-228): the one run of 2026-12-22 at commit `3e37b7c`
(`family_risk.py confirm --registered D-227 --workers 4`, macOS arm64, Python 3.12.15, numpy
2.5.3; 1598 s, 1.1 GB peak resident memory in the main process). 1,000 worlds were built at each
level and none raised `WorldError`. The rule fails at levels 0, 1 and 4, so the cells `L0`, `L1`,
`L4` and `L4T` carry the mark. The smallest distance to a cap is 8 standard errors (level 0). At
level 4 FR1 reads the clean features, while the baselines behind the cap read defective records
([Limitations](limitations.md#the-family-of-worlds-is-public)).

| Level | FR1 | Standard error | Median | Worlds above the cap | Cap | FR1 − cap | Rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.9177 | 0.0011 | 0.9243 | 68.1 % | 0.9086 | 0.0090 | fails |
| 1 | 0.9508 | 0.0012 | 0.9620 | 91.9 % | 0.8986 | 0.0522 | fails |
| 2 | 0.7338 | 0.0017 | 0.7366 | 4.8 % | 0.8107 | −0.0769 | holds |
| 3 | 0.6225 | 0.0016 | 0.6233 | 17.8 % | 0.6755 | −0.0531 | holds |
| 4 | 0.6393 | 0.0016 | 0.6403 | 88.2 % | 0.5797 | 0.0597 | fails |

**Result of W4** (as measured, D-234): the seven reference entries, fitted once on 2026-12-22 on the
48 open tasks at commit `ed4d710` (`leaderboard/baselines/run.py`, the same machine and versions;
16 min, 4.1 GB peak for the additive model). The rule fails for `L2` and `L3`. With the result of
W3 **all six cells carry the mark `family-informative`**.

| Cell | Dictionary model | Best fitted baseline | FR2 | Tasks in which the dictionary model wins | Rule |
| --- | --- | --- | --- | --- | --- |
| `L0` | 0.9358 | 0.9904 (`baseline-glm`) | −0.0546 | 0 of 8 | holds |
| `L1` | 0.9463 | 0.9817 (`baseline-gam`) | −0.0354 | 0 of 8 | holds |
| `L2` | 0.9166 | 0.8998 (`baseline-lightgbm`) | 0.0169 | 7 of 8 | fails |
| `L3` | 0.7727 | 0.7692 (`baseline-lightgbm`) | 0.0034 | 5 of 8 | fails |
| `L4` | 0.6476 | 0.6734 (`baseline-lightgbm`) | −0.0258 | 0 of 8 | holds |
| `L4T` | 0.6099 | 0.6439 (`baseline-lightgbm`) | −0.0339 | 0 of 8 | holds |

[Baseline results](results/suite-2027.1-open.md) has every Score.

**The wide family: not adopted** (2026-12-22, D-217). The plan of the stage had a second, wider
family of worlds behind a knob `world_structure`, with two more criteria: W2, the level criteria
on the worlds 4000–4019, and W5, no world that fails to build. Its no-go rule was approved by the
owner before the runs (D-174): if levels 0 and 2 do not both pass on the tuning worlds after at
most two tuning passes, the knob is removed. After the second pass:

| Level | Realism checks | Level criteria on the tuning worlds | Candidate |
| --- | --- | --- | --- |
| 0 | hold | the drift margin is below 4 noise sd in 1 of 20 worlds (3.82) | no |
| 1 | `bonus_malus` has too small an effect in 10 of 100 worlds (at most 5 allowed) | additive − linear below 0.08 in 2 of 100 worlds | no |
| 2 | hold | hold | yes |
| 3 | hold | 12 of 15 hold, 3 not measured | no verdict |
| 4 | hold | the severity `GammaGLM` misses 4 noise sd in 17 of 20 worlds | no |

Level 0 failed, so the knob was removed before `1.0.0rc1` and W2 and W5 lapsed. The numbers of
both passes are in spec §14.2. The code is in the history at commit `ff91df2`.

## Checklist (X1–X14)

| # | Criterion | Needed for | State |
| --- | --- | --- | --- |
| X1 | Fast suite green, with coverage ≥ 90 % | `1.0.0rc1` | done: 7282 passed, 153 skipped, coverage 98 % |
| X2 | Default path frozen: W1 | `1.0.0rc1` | done: W1 holds |
| X3 | Wide family: the no-go outcome recorded; family risk: W3 run once and reported | `1.0.0rc1` | done: no-go recorded (D-217), W3 reported (D-228) |
| X4 | Suite: derivation vectors; `suite-tiny` and `suite-practice` build, verify and round-trip; the open half of `suite-2027.1` equals its committed manifest | `1.0.0rc1` | done: 12 practice tasks and 48 open tasks verified, 0 mismatches |
| X5 | Leaderboard rehearsal with a local forge and the practice key, including the hostile cases | `1.0.0rc1` | done: 25 steps and 9 checks, on both practice suites |
| X6 | Baseline results on the 48 open tasks (D-182); W4; the marks written | `1.0.0rc1` | done: 48 open tasks, W4 and the marks (D-234) |
| X7 | Release rehearsal, including `mkdocs build --strict` and the API snapshot | `1.0.0rc1` | done: checks L4 and L5 pass |
| X8 | Local reproducibility L1–L3: lower bounds; numpy 2.2, 2.3 and 2.4; x86-64 | `1.0.0rc1` | done: checks L1, L2 and L3 pass |
| X9 | Gates G1–G4 and G6 green on runners on the release commit | `1.0.0` | done on 2026-12-26: green on `814fdd4`, G4 on `acd0d02` (release record) |
| X10 | Practice round in public: an outside person submits using only the documentation | nothing since D-242; `1.0.0` before | open: nobody outside has submitted yet. The practice round (D-239) ended without an outside person; the first outside entry for `suite-2027.1` that needs no help meets the criterion (D-247) |
| X11 | Gate G5: the open half reproduced on three systems; the hidden half verified | `1.0.0` | done on 2026-12-26: 48 open tasks on three systems and 72 hidden tasks, 0 mismatches (release record) |
| X12 | The D-071 criterion run on 1000–1019 and 5000–5019 at 1,000,000 policies and reported | `1.0.0` | done locally: pass (above) |
| X13 | Tag, PyPI, suite release, reference entries scored, leaderboard switched on | the end of the stage | tag, PyPI and suite release done on 2026-12-26 by the owner; the seven reference entries scored on all 120 tasks on the same day (D-247). The leaderboard was switched on that day at the owner's word; the first sweep, run 52050764723, succeeded (D-248) |
| X14 | Preprint read by the owner | none | pending (owner) |

**Evidence for X1–X8** (2026-12-22, commit `43d37a8`, macOS arm64, Python 3.12.15 and numpy 2.5.3
unless named otherwise). Later commits of the stage change documents and one
comment only. X3, X6 and X12 were measured once, at the commits named in their results above.

| # | Command | Result | Time, peak memory |
| --- | --- | --- | --- |
| X1 | `ruff check .`, `ruff format --check .`, `mypy` | clean | — |
| X1 | `pytest --cov`, in four parallel parts | 7282 passed, 153 skipped (152 need `--runslow`, one waits for the release pull request); coverage 98 % | 6.6 min, 2.6 GB |
| — | the statistical tests outside the acceptance modules, `pytest --runslow -m slow`; also with Python 3.14, numpy 2.5.5 and pandas 3.1.2 | 56 passed on each | 17 min, 4.4 GB |
| X4 | `insbench suite build --suite suite-practice --all --archives`, then `verify --all --full` | the manifest equals the committed one byte for byte; 12 tasks, 0 mismatches | 107 s, 1.2 GB |
| X4 | `insbench suite verify --suite suite-2027.1 --open --regenerate` | 48 tasks, 0 mismatches | 86 s, 0.9 GB |
| X4 | derivation vectors, round trip and build of `suite-tiny`: `tests/suite`, part of X1 | pass | — |
| X5 | `python -m leaderboard.rehearsal`, for `suite-tiny` and `suite-practice` | 25 steps, 9 checks each | 73 s and 205 s, 1.2 GB |
| X7 | `uv build`, `twine check --strict`, `tools/release_check.py dist` and `source --dry-run`, smoke test of the wheel on Python 3.14, numpy 2.5.5 (L4) | D1–D5 and S1–S10 hold | 23 s, 0.3 GB |
| X7 | `mkdocs build --strict` with an empty results directory, Python 3.14 (L5) | no warning | 2 s |
| X8 | the whole fast suite on Python 3.11 with the lowest versions, numpy 2.1.0 (L1) | 7271 passed, 164 skipped (11 more than X1, for want of pyarrow and the documentation tools) | 8 min in three parallel parts |
| X8 | the frozen-data tests at numpy 2.2, 2.3 and 2.4, Python 3.13 (L2) | 444 passed on each | 2 min, 0.8 GB |
| X8 | the frozen-data tests on x86-64 under Rosetta 2, Python 3.12, numpy 2.5.5 (L3) | 444 passed | 2 min, 0.9 GB |

`1.0.0rc1` needs X1–X8; the tag `v1.0.0` needs X9, X11 and X12; the stage
is complete with X13. The overview's clause on an external participant is unmet until X10 is done
(D-242).
