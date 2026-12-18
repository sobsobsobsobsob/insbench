# Acceptance of v1.0

v1.0 changes no data of levels 0–4, so its acceptance protocol has three parts (spec §14.14,
D-184): the criteria of the wide family on fresh pre-registered worlds (W1–W5), the D-071
severity criterion at its decided size, and a checklist of the deliverables (X1–X14). The
overview's two acceptance clauses are X10 (an external participant submits without help) and
X11 (generation of the whole suite is reproduced in CI). No threshold, criterion or world list
of this page is changed after its run.

Until GitHub Actions runs for the repository, every result on this page is verified locally
and CI is pending (D-185).

!!! note "To be completed by the packages WIDE-T and CLOSE"
    The results of W1–W5 and the state of X1–X14 are written here as measured when they are
    run: the date, the commit, the per-world tables with the median and the smallest margin
    with its world, the run time and the peak memory. Only the D-071 result exists so far.

## Pre-registered worlds

| `dgp_seed` | Criteria | Registered before any world of the range exists |
| --- | --- | --- |
| 4000–4019 | W2 | the registration entry of D-174 |
| 10000–10999 | W3, W5 | the registration entry of D-174 |
| 5000–5019 | the D-071 criterion | D-179 |
| 1000–1019, 2000–2019, 3000–3019 | the criteria of v0.1–v0.4, unchanged, with the D-071 criterion at 1,000,000 policies on 1000–1019 | D-023, D-090, D-129 |

These worlds are generated only by their registered tests and tools; the benchmark tools refuse
them, and tuning and probes use `dgp_seed` 0–99 only.

## The D-071 severity criterion

In each world $d$ of 1000–1019 and of 5000–5019: `make_task(0, n_policies=1_000_000,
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

## Criteria of the wide family (W1–W5)

A level is a *candidate* for the wide family (the knob `world_structure`) if it passes every
level criterion and the realism checks on the tuning worlds; a candidate *qualifies* if it
passes W2 and W5.

| # | Criterion | Worlds | Consequence of failure, fixed in advance |
| --- | --- | --- | --- |
| W1 | The data under `"narrow"` equal those of v0.4: `tests/test_frozen.py` green and every golden data file unchanged | the golden cells | the stage does not close |
| W2 | At each candidate level, every criterion of its level, under `"wide"` | 4000–4019 | the level does not qualify; nothing is retuned |
| W3 | The zero-data family prior FR1 stays at least 0.08 below the reference Score, at each level | 10000–10999 | the cells of the level carry the mark `family-informative` |
| W4 | The pair-conditional dictionary model FR2 is at most −0.02 per cell, on the 8 open tasks of the cell | open tasks of `suite-2027.1` | the cell carries `family-informative` |
| W5 | No world of a candidate level fails to build | 10000–10999 | the level does not qualify |

If levels 0 and 2 do not both qualify, the knob `world_structure` is removed before `1.0.0rc1`,
every cell is narrow, and the outcome "tracks only" is recorded (D-174, owner-approved).

**Results:** not run yet.

## Checklist (X1–X14)

| # | Criterion | Needed for | State |
| --- | --- | --- | --- |
| X1 | Fast suite green, with coverage ≥ 90 % | `1.0.0rc1` | to be reported |
| X2 | Default path frozen: W1 | `1.0.0rc1` | to be reported |
| X3 | Wide family: W2, W3 and W5 run once and reported, or the no-go outcome recorded | `1.0.0rc1` | to be reported |
| X4 | Suite: derivation vectors; `suite-tiny` and `suite-practice` build, verify and round-trip; the open half of `suite-2027.1` equals its committed manifest | `1.0.0rc1` | to be reported |
| X5 | Leaderboard rehearsal with a local forge and the practice key, including the hostile cases | `1.0.0rc1` | to be reported |
| X6 | Baseline results on the 48 open tasks (D-182); W4; the marks written | `1.0.0rc1` | to be reported |
| X7 | Release rehearsal, including `mkdocs build --strict` and the API snapshot | `1.0.0rc1` | to be reported |
| X8 | Local reproducibility L1–L3: lower bounds; numpy 2.2, 2.3 and 2.4; x86-64 | `1.0.0rc1` | to be reported |
| X9 | Gates G1–G4 and G6 green on runners on the release commit | `1.0.0` | pending (needs Actions) |
| X10 | Practice round in public: an outside person submits using only the documentation | `1.0.0` | pending (owner) |
| X11 | Gate G5: the open half reproduced on three systems; the hidden half verified | `1.0.0` | pending (needs Actions) |
| X12 | The D-071 criterion run on 1000–1019 and 5000–5019 at 1,000,000 policies and reported | `1.0.0` | done locally: pass (above) |
| X13 | Tag, PyPI, suite release, reference entries scored, leaderboard switched on | `1.0.0` | pending (owner) |
| X14 | Preprint read by the owner | none | pending (owner) |

`1.0.0rc1` needs X1–X8; `1.0.0` needs X9–X13.
