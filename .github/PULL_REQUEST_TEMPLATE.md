<!--
Code and documentation changes. A leaderboard submission follows the instructions of
docs/leaderboard/submit.md instead and touches only leaderboard/submissions/.
-->

## What and why

<!-- One task, one pull request. Name the issue, the decision (docs/decisions.md) or the
section of docs/spec.md that the change implements. -->

## Checklist

- [ ] Tests cover the change; `ruff check .`, `ruff format --check .`, `mypy` and
      `pytest --cov` (coverage at least 90 %) pass locally.
- [ ] New or changed public objects have numpydoc docstrings with an example.
- [ ] `CHANGELOG.md` has an entry under `## [Unreleased]`.
- [ ] A decision the specification leaves open is recorded in `docs/decisions.md`.
- [ ] Public API changed: the snapshot is rewritten with
      `python -m tests.test_public_api --write`, and the CHANGELOG entry says what changed
      (after 1.0.0 a removal or an incompatible change needs a new major version).
- [ ] Generated data: unchanged. Within major 1 no change of generated data is possible
      (invariant 8; `tests/test_frozen.py` and the golden tests must pass untouched).
- [ ] Workflows changed: every action stays pinned to a full commit SHA with the release
      named in a comment, and `tests/test_hygiene.py` and `tests/test_release_files.py` pass.
