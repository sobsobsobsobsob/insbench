# Changelog

All notable changes to insbench are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

**Data changes.** Before 1.0, any change that alters generated data for the
same insbench inputs (parameters and seeds) is listed under "Data changes" in
the release where it happens (invariant 8). After 1.0, generated data does not
change within a major version.

## [Unreleased]

### Added

- Project foundation (v0.0): packaging with hatchling, MIT code license, CC0
  data license, README, CONTRIBUTING, AGENTS.md.
- `insbench.rng`: named random streams. World streams are fed by `dgp_seed`,
  sample streams by `seed`; the domain is part of the stream key, so the two
  never coincide. Stream roots are registered (append-only) with sub-streams per
  feature. Seeds are validated to `[0, 2**128)`, and the bit generator is
  `PCG64DXSM`.
- Tests: independence and isolation of streams (adding a stream leaves existing
  streams unchanged), a static check that randomness only flows through
  `insbench.rng`, and hypothesis property tests.
- Golden-test framework (`tests/golden`) with snapshots of the raw streams and
  of the numpy distribution primitives the generator will use;
  `pytest --update-golden` rewrites them.
- CI: ruff, mypy (strict) and pytest on Python 3.11–3.14 × Linux, macOS,
  Windows; a minimum-versions job (numpy 2.1, scipy 1.14.1, pandas 2.2.3); a
  nightly job for statistical tests and pre-release dependencies.
- Documentation: `docs/spec.md` (data generating process and evaluation for
  v0.1), `docs/decisions.md`, `docs/calibration.md`.

### Changed

- Project overview amended with the owner's approval: stream keys include the
  domain, seeds stop below 2**128, invariant 1 accounts for the numpy version,
  Python ≥ 3.11, orthogonalised components, Score relative to the best
  constant, coefficient recovery via a joint Wald test, λ no longer rounded,
  exposure in days, new knobs `full_year_share` and `step_share`. See
  `docs/decisions.md`.

### Data changes

- None: there is no data generator yet.
