# insbench

**Status: pre-alpha (v0.0 — foundation).** Nothing here generates data yet; the
first usable release is v0.1. See [the roadmap](docs/PROJECT_OVERVIEW.md).

insbench is a Python library that generates synthetic insurance datasets with a
**known ground truth** and **tunable difficulty**, and scores models against
the oracle. It is a task generator, not a single dataset: every *world* is
defined by a difficulty level, a set of knobs and a `dgp_seed`, and for every
policy the true expected claim frequency is known.

Because the truth is known, a model can be scored by how far its predicted
frequency is from the best possible prediction (expected excess deviance), not
only by its fit to noisy observed claims.

## Disclaimer

Synthetic data from insbench reflects the assumptions of the generator, not
real insurance risk. **Do not use it to set real premiums.**

## Licensing

- Source code: [MIT](LICENSE).
- Generated data (policy, claim and truth tables, world cards): dedicated to the
  public domain under [CC0 1.0](DATA_LICENSE).

## Development

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                 # fast test suite
pytest --runslow       # include statistical checks
ruff check . && ruff format --check . && mypy
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and
[docs/spec.md](docs/spec.md) for the data generating process.
