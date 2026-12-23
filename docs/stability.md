# Stability and versioning

insbench follows [Semantic Versioning 2.0.0](https://semver.org/) from version 1.0.0; version
strings follow PEP 440 (`1.0.0.dev0`, `1.0.0rc1`, `1.0.0`). This page is the normative wording
of the contract (spec §14.11, D-176) and declares the public API. Anything that is not listed
here as public is internal and may change in any release, even if it can be imported.

Versions before 1.0.0 (0.1.0.dev0 to 0.4.0.dev0, and the development and release-candidate
versions of 1.0.0) were never released and carry no promise.

## Four version numbers

| Axis | Identifier | Changes when |
| --- | --- | --- |
| Package | `MAJOR.MINOR.PATCH` (`insbench.__version__`) | see [What a release may change](#what-a-release-may-change) |
| Card schema | integer `schema_version` (`Card.schema_version`; 4 at 1.0.0) | a knob is added, or a key of the card changes meaning or goes away; every 1.y reads every card written by a 1.x with x ≤ y, from schema 4 on |
| Suite | `suite-YYYY.N` (`suite-2027.1`) | a new set of tasks is cut; a published suite never changes, and an error is corrected by a new suite |
| Leaderboard rules | rule version (`2027.1-r1`), recorded in every result; the submission format has its own integer `schema` (1) | the scoring rule, a limit or the submission format changes |

Every 1.x release regenerates the open tasks of every suite published under major 1, and Scores
are comparable within one suite and one rule version only.

## What a release may change

| Release | May |
| --- | --- |
| PATCH | fix bugs without changing the public API or generated data; admit a numpy feature release to the verified list after verification; change documentation |
| MINOR | add public names; add optional parameters whose defaults keep the earlier behaviour; add knobs whose defaults leave every earlier output bit-identical; add levels, commands and options; append fields to result objects and keys to `to_dict()`; add a card schema with an upgrader; deprecate (see [Deprecation](#deprecation)); change a baseline's defaults (changelog heading "Baseline results"); drop an end-of-life Python or raise a dependency lower bound that is at least 24 months *(prov.)* old; change anything provisional |
| MAJOR | remove or change incompatibly anything stable; change generated data for any input that an earlier release of the same major accepted |

## Python API

**Stable:** the names in `insbench.__all__` and in `insbench.baselines.__all__`, documented in
the [API reference](api/index.md):

- `insbench` (15 entries): `make_task`, `list_levels`, `postcode_table`, `Task`, `Dataset`,
  `Report`, `Calibration`, `Ceilings`, `Card`, `WorldError`, `ReproducibilityWarning`,
  `evaluate`, `evaluate_severity`, `evaluate_pure_premium` and `__version__`;
- `insbench.baselines` (12 names): `Model`, `FrequencyModel`, `Null`, `Oracle`, `PoissonGLM`,
  `PoissonGAM`, `GammaGLM`, `PoissonGLMM`, `LightGBMPoisson`, `LightGBMTweedie`,
  `coefficient_recovery` and `CoefficientRecovery`.

**Provisional:** the package `insbench.suite` as a whole; it may change in a minor release, and
each change is listed in the changelog.

For the stable names the contract covers:

- the names themselves;
- parameter names, their order, their kinds (positional-only, keyword-only, ...), their
  defaults and their type annotations (the package ships `py.typed`);
- documented return values;
- the fields and the `to_dict()` keys of the result objects `Report`, `Calibration`,
  `Ceilings`, `Card` and `CoefficientRecovery`; new fields are appended at the end, and a field
  is never removed within major 1 (a superseded field stays and is documented as superseded);
- the fields and the constructor of `Dataset`, the only public constructor among the data
  classes;
- the exception class named in a "Raises" section of a docstring (a later release may raise a
  subclass of it), and warning categories.

A value that is documented as undefined may change. One such value is `Report.score` when
`Report.best_constant_excess` is of the size of rounding error (λ varies only in its last
bits): the Score is then meaningless, and a later release may return NaN there.

## Generated data

**Data clause.** For every call `make_task(level, n_policies=..., dgp_seed=..., seed=...,
overrides=...)` that release 1.a accepts, every later release 1.b returns the same data in a
verified environment:

- `Task.data`, `Task.clean_data(on)`, `Task.truth(on)`, both parts of
  `Task.split(kind, test_size)`, the claims tables, and `postcode_table(n)`;
- integer, boolean, categorical, string and date columns bit for bit, floating-point columns
  within a relative tolerance of 1e-10;
- the files of `insbench generate` hold these tables; their bytes are equal only where the
  floats are bit-equal.

Metric definitions do not change within a major version. The clause covers seeds of type `int`
(numpy integers are converted to `int`). The keyed seeds of the hidden suite tasks are internal
and outside the Python API: the data of the hidden tasks of a suite are fixed by the suite
axis, that is by the published files and the manifest.

**Verified environment:** CPython 3.11 to 3.14 on x86-64 Linux, x86-64 Windows or arm64 macOS,
with a numpy feature release from this list:

Verified numpy releases: 2.1, 2.2, 2.3, 2.4, 2.5 (macOS arm64 only, CI pending).

The requirement stays `numpy>=2.1,<3`. numpy guarantees its random streams only within a
feature release (NEP 19), so a feature release enters the list only after the golden snapshots
pass on it on the three systems; a patch release of insbench extends the list. The list holds
what was verified on macOS arm64 (the local checks of spec §14.13.5 and the reference
environment, numpy 2.5.3), and it is labelled so. The golden snapshots also passed on Linux and
Windows in the first runs of the stage branch (D-238). Only runs on the release commit count,
so the label goes away in the release pull request of 1.0.0.

On a numpy feature release outside the list, `make_task` emits one
`insbench.ReproducibilityWarning` per process. The warning is keyed on numpy only: on a
platform outside the verified environment (for example Linux arm64 or macOS x86-64) nothing
warns, and the clause does not apply.

The tolerance of 1e-10 is established for the verified environments by the golden snapshots,
not proven for every world. Worlds whose design has a condition number above `MAX_CONDITION` =
1e4 are refused with `WorldError` (a `dgp_seed` that builds a world in 1.0 builds the same
world in every 1.x, and one that raises keeps raising), and the tolerance holds for every
admissible world only up to a condition number of about 1e3 (spec §14.12.7).

**Errata.** A bug in the generator whose fix would change data is not fixed within a major
version. It is listed under "Errata" on the page [Limitations](limitations.md#errata); a fix
may be offered through a knob that is off by default; a fix on the default path is 2.0.0 and
starts a new suite.

**Not data:** the bytes of a card (they hold version strings, and the floats of
`calibration["achieved"]` may differ in the last digits across numpy versions), and the
numerical results of the baseline models (they depend on statsmodels, patsy, lightgbm and the
linear-algebra library).

## World cards

insbench 1.0 writes cards of schema 4, the layout of insbench 0.4, and reads them as they are.
Every 1.y reads a card of schema 4 or later written by any 1.x: once a release raises the
schema, `Card.from_dict` and
`Card.from_json` upgrade an older one. The upgrade is lossless: the result equals the card
that 1.y writes for the same task, except for the two version strings (`insbench_version` and
`numpy_version`), which keep their values. A card of a newer schema is refused, and so are the
schemas 1 to 3 of the development versions. Seeds are integers below `2**128` and of type
`int`; JSON readers that store numbers as doubles lose them.

## Command line and files

Stable: `insbench generate` with the options `--out`, `--level`, `--n-policies`, `--dgp-seed`,
`--seed`, `--set`, `--format` and `--overwrite`; `insbench levels`; `insbench --version`;
`python -m insbench`; the exit status 0 (success), 1 (output cannot be written), 2 (invalid
arguments) and 130 (interrupted); options are never abbreviated; the output file names, the
column names and their order, the CSV conventions (UTF-8, `\n`, the shortest float
representation, dates `YYYY-MM-DD`, an empty field for a missing value) and the column types of
the Parquet files.

Not covered: the text written to stdout, the help text, the summary line and the bytes of a
Parquet file. The command `insbench suite` and every sub-command under it are provisional, like
`insbench.suite`.

## Suites and the leaderboard

A published suite is immutable: its files, manifest and checksums never change, and an error is
corrected by a new suite. Every 1.x release regenerates the open tasks of every suite published
under major 1 (checked in continuous integration by the workflow "Suite (open)"). The files of
a suite are the reference; the generator reproduces them in a verified environment. Scores
compare within one suite and one rule version only. See [the suite](suite.md) and
[the leaderboard rules](leaderboard/rules.md).

## Baseline models

`insbench.baselines` is public API: the class names, the constructor arguments, `fit`, `predict`
and the documented attributes are covered. Their numbers are results, not a contract: baseline
predictions and Scores may differ between insbench releases and between versions of statsmodels,
patsy, lightgbm and the linear-algebra library. A change of a baseline's defaults is a minor
change, listed under "Baseline results" in the changelog. Published baseline results name the
versions that produced them.

## Deprecation

A stable name, parameter, option, knob or card key is removed only in a major release, after it
has been deprecated for at least two minor releases and at least six months *(prov.)*. A
deprecated item keeps working and emits `FutureWarning` with the text
``insbench: `<name>` is deprecated since <since> and will be removed in <removal>; use
`<instead>`.`` Provisional names change without a deprecation cycle. Every deprecation is listed
under "Deprecated" in the changelog and in this table:

| Name | Deprecated since | Removed in | Use instead |
| --- | --- | --- | --- |

Nothing is deprecated at 1.0.0: nothing was released before it.

## Supported environments

A minor release may drop a Python version that has reached its end of life and raise the lower
bound of a dependency that is at least 24 months *(prov.)* old. Patch releases never do. Old
installers stay on the last compatible release through `requires-python`. Security and
benchmark-integrity fixes are made on the latest minor release only.

## Not covered

- every module other than `insbench` and `insbench.baselines` (for example `insbench.config`,
  `insbench.metrics`, `insbench.task`, `insbench.card`, `insbench.components`), whether or not
  its name starts with an underscore, and every name that starts with an underscore;
- the provisional `insbench.suite` and `insbench suite` (the file formats of a published suite
  are fixed by the suite axis, not by this list);
- the constructors of `Task`, `Report`, `Calibration`, `Ceilings`, `Card` and
  `CoefficientRecovery`: insbench builds these objects;
- printed text: exception and warning messages, `repr` and `str` of every object, the `Report`
  table, command-line help and stdout (exception and warning *classes* are covered; a later
  release may raise a subclass);
- pickles across insbench versions, or across pandas major versions: a pickle is supported
  within one environment only;
- running time and memory use;
- the numerical results of baseline models, and the `booster` object of the LightGBM models,
  which belongs to lightgbm;
- the instance attribute `n_knots` of `PoissonGAM` and the properties `n_outer` and `spatial`
  of `PoissonGLMM` (their constructor arguments are covered); the module constants behind the
  public values, whose public paths are `Card.schema_version`, `Card.data_license`,
  `Card.disclaimer` and `LightGBMPoisson().hyperparameters`;
- the bytes of card JSON, and CSV and Parquet bytes across platforms;
- `tests/`, `benchmarks/`, `leaderboard/` and `tools/` of the repository.
