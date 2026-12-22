# Instructions for AI agents

The single source of requirements is
[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) (in English). Read it,
together with [docs/decisions.md](docs/decisions.md) and the open questions in
the overview, before starting a roadmap stage. Priority on conflict: the
owner's explicit instructions in the current session → the overview's hard
invariants → the rest of the overview → decisions recorded in
`docs/decisions.md`.

- Mathematics of the generator and the metrics: [docs/spec.md](docs/spec.md).
- Calibration targets and sources: [docs/calibration.md](docs/calibration.md).
- Workflow, checks and golden-test protocol: [CONTRIBUTING.md](CONTRIBUTING.md).

## Commands

```bash
pip install -e ".[dev,baselines,parquet]"   # on macOS, LightGBM also needs: brew install libomp
ruff check . && ruff format --check . && mypy
pytest --cov                # fast suite (about 13 min in one process: 7111 passed, 153 skipped)
pytest --runslow            # with statistical tests and the acceptance protocols of v0.1 and v0.2 (not yet
                            # measured for v0.3 and v0.4; acceptance about 75 s in v0.2, plus about 50 s (prov.)
                            # for the D-179 severity criterion on 1,000,000 policies in worlds 1000-1019 and
                            # 5000-5019); skips every v0.3 and v0.4 acceptance test
pytest --runslow --runv03   # also the v0.3 acceptance on worlds 2000-2019 except drift (acceptance module 4.5 min;
                            # the whole run 16 min and 4.6 GB on a 10-core laptop)
pytest --runslow --runv03 --rundrift -m drift   # the v0.3 drift criterion alone (about 26 min, 5.2 GB)
pytest --runslow --runv04   # also the v0.4 acceptance on worlds 3000-3019 (acceptance module 16 min, 6.1 GB)
pytest --runslow --runv04 -m v04_acceptance     # the v0.4 acceptance alone (nightly job v04)
pytest 'tests/golden/test_golden_<module>.py::<test>[<case>]' --update-golden   # only for intended data
# changes and only on the affected cases (node id or -k): it rewrites every file it covers, meta line with the
# insbench version included, even within one module (CONTRIBUTING.md); record the change in CHANGELOG
python benchmarks/generation.py                         # time and memory budget (levels 0-4), before a release
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 --ceilings-only
python benchmarks/score_table.py run tuning3.jsonl --levels 3 --first 0 --last 99 --seed 0 --ceilings-only
# tune presets against the ceiling and share criteria on dgp_seed 0-99 only (--ceilings-only fits no model);
# acceptance worlds 1000-1019 (D-023), 2000-2019 (D-090) and 3000-3019 (D-129) are never used for tuning;
# 5000-5019 and 10000-10999 (D-157) are reserved for v1.0 and built only by their registered test or tool;
# 4000-4019 stay reserved and are never built (D-217)
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19 \
    --targets frequency severity pure_premium                       # Scores for reports
python benchmarks/score_table.py run models3.jsonl --levels 3 --first 0 --last 19 --seed 0 \
    --workers 2                                                     # level 3: PoissonGLMM against the GLMs
python benchmarks/score_table.py run models4.jsonl --levels 4 --first 0 --last 4 --seed 0 \
    --workers 2                                    # level 4: Scores clean, observed and observed->clean, L4.1-L4.3
python benchmarks/score_table.py run v04.jsonl --levels 4 --first 3000 --last 3019 \
    --workers 2                                    # the v0.4 acceptance worlds, protocol only (stage report)
python benchmarks/learning_curves.py run curves.jsonl --levels 1 2   # Scores against n_policies (--target)
python benchmarks/realism.py run realism.jsonl                       # generated portfolios against calibration.md
python benchmarks/drift_table.py run screen.jsonl --levels 0 1 2 3 --first 0 --last 99 --seed 0 \
    --setting F --proxies-only --workers 4                          # drift tuning screen (fits only Null)
python benchmarks/drift_table.py run drift.jsonl --first 0 --last 19 --seed 0 --workers 3   # Scores out of time
python benchmarks/drift_table.py summary drift.jsonl                # against random, per level, model, world
python benchmarks/level4_tuning.py screen screen4.jsonl --candidates 0 --workers 4     # level-4 tuning rule
python benchmarks/level4_tuning.py confirm confirm4.jsonl --candidates 0 --workers 3   # (D-140; seeds 0-99 only)
python benchmarks/level4_tuning.py summary screen4.jsonl confirm4.jsonl              # verdict and next step
insbench generate --out data --level 4                               # the command line (also python -m insbench)
```

## Rules

- Work in short iterations: one task, one branch, one PR with green CI. Stop at
  the end of a stage and report; the owner accepts stages.
- Ask the owner before changing a hard invariant or the public API (after
  0.1), choosing a license or name, adding a core dependency, publishing
  anything (PyPI, releases, making the repository public, public messages), or
  using calibration numbers without a source.
- Record your own decisions in `docs/decisions.md`.
- Never relax test thresholds, commit real data, trade reproducibility for
  speed, or publish on behalf of the project without confirmation.
