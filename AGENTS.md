# Instructions for AI agents

The single source of requirements is
[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) (in Russian). Read it,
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
pip install -e ".[dev,baselines]"   # on macOS, LightGBM also needs: brew install libomp
ruff check . && ruff format --check . && mypy
pytest --cov                # fast suite
pytest --runslow            # with statistical tests and the acceptance protocol (about 15 min, one process)
pytest --update-golden      # only for intended data changes; record them in CHANGELOG
python benchmarks/generation.py                         # time and memory budget, before a release
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 99
# tune presets on dgp_seed 0-99 only; acceptance worlds 1000-1019 are never used for tuning (D-023)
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
