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
pytest --cov                # fast suite
pytest --runslow            # with statistical tests and the acceptance protocol (about 6 min; acceptance about 75 s)
pytest --update-golden      # only for intended data changes; record them in CHANGELOG
python benchmarks/generation.py                         # time and memory budget, before a release
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 --ceilings-only
# tune presets against the ceiling criteria on dgp_seed 0-99 only (--ceilings-only fits no model);
# acceptance worlds 1000-1019 are never used for tuning (D-023)
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19 \
    --targets frequency severity pure_premium                       # Scores for reports
python benchmarks/learning_curves.py run curves.jsonl --levels 1 2   # Scores against n_policies (--target)
python benchmarks/realism.py run realism.jsonl                       # generated portfolios against calibration.md
insbench generate --out data --level 2                               # the command line (also python -m insbench)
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
